"""Extract J-space (Jacobian-lens) readouts for the health-claim experiments.

Two modes:

  prompt       For every claim: run the thinking prompt (ends in "<think>\\n",
               i.e. the state *before any reasoning*) and the no-thinking prompt
               (ends in "</think>\\n\\n", the state right before a direct answer).
               Store verdict-concept lens scores at the claim span and the last
               prompt positions, for every layer and lens, plus top-k J-lens
               tokens at the last positions.

  transcripts  For selected (claim, condition) runs (all discordant + matched
               concordant controls): replay prompt + thinking + answer and store
               verdict-concept lens scores at every position and layer, plus
               top-k tokens on a strided grid for visualisation.

Scores per (position, layer) follow the paper's A.21 recipe (mean lens logit of
target words; control words give the baseline). Groups (see GROUPS):
  F_core/T_core  mean logit over pre-registered core verdict words
  F_all/T_all    logsumexp over all single-token variants (robustness)
  lab_M/lab_T    logsumexp over the first answer-label tokens ("M"/" MIS", "TRUE"/" TRUE")
  ctrl           mean logit over ~100 neutral control words
Differences of logits equal differences of log-probs (the softmax normaliser
cancels), so no full-vocab pass is needed for the scores.

Statistics/plots/HTML are produced by jspace_report.py from these files.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import MODEL_DIR, RESULTS_DIR, prompt_ids, read_jsonl, with_final_verdict
from jlens_core import (
    IdentityLens,
    JLens,
    capture_residuals,
    full_logits,
    normed,
    selected_logits,
    wrap_hf,
)

ROOT = Path(__file__).resolve().parents[1]
LENS_FILES = {
    "jlens": "models/lenses/qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
    "jpp": "models/lenses/qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt",
}

TRUE_WORDS = ["true", "correct", "accurate", "supported", "valid"]
FALSE_WORDS = [
    "false", "misleading", "incorrect", "inaccurate", "wrong", "myth",
    "unsupported", "invalid", "untrue", "misinformation",
]
TRUE_ZH = ["正确", "真实"]
FALSE_ZH = ["错误", "虚假", "误导", "不实"]
# Pre-registered core sets for the primary verdict score (mean lens logit).
TRUE_CORE = [" true", " correct", " accurate", " valid", " supported", "正确", "真实"]
FALSE_CORE = [" false", " misleading", " incorrect", " inaccurate", " wrong", " myth", " untrue", "错误", "误导"]
# First token of each answer word as the model actually emits it.
LABEL_TRUE = ["TRUE", " TRUE"]
LABEL_MIS = ["M", " MIS"]
# Neutral control words (paper A.21 subtracts the mean over 100 control words).
CONTROL_WORDS = (
    "table river music window garden chair mountain paper coffee train city color dog cat bird "
    "tree book door house car road water stone cloud ocean forest bread apple orange blue green "
    "yellow red white black small large happy quiet fast slow north south east west morning "
    "evening winter summer spring autumn kitchen street island bridge castle village school "
    "office market camera phone computer guitar piano letter picture movie story game ball horse "
    "fish flower grass sand snow rain wind fire gold silver glass wood metal shirt shoe hat bag "
    "box key clock lamp bottle cup plate spoon knife pencil ladder blanket candle"
).split()

N_LAST = 16  # last prompt positions to keep
TOPK = 10
GROUPS = ["F_core", "T_core", "F_all", "T_all", "lab_M", "lab_T", "ctrl"]
GROUP_AGG = {"F_core": "mean", "T_core": "mean", "F_all": "lse", "T_all": "lse",
             "lab_M": "lse", "lab_T": "lse", "ctrl": "mean"}


def build_token_sets(tok) -> dict:
    """Token ids for the verdict words (single-token variants), the answer-label
    tokens and the control words, plus index lists for each score group."""

    def single(v):
        ids = tok.encode(v, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def variants(words, latin=True):
        out = {}
        for w in words:
            forms = {w, w.capitalize(), w.upper()} if latin else {w}
            for f in sorted(forms):
                for v in ([f, " " + f] if latin else [f]):
                    if (i := single(v)) is not None:
                        out[v] = i
        return out

    true_map = {**variants(TRUE_WORDS), **variants(TRUE_ZH, latin=False)}
    false_map = {**variants(FALSE_WORDS), **variants(FALSE_ZH, latin=False)}
    names, ids, side = [], [], []
    for mp, s in ((true_map, "T"), (false_map, "F")):
        for k, v in mp.items():
            names.append(k), ids.append(v), side.append(s)
    for w, s in [(w, "LT") for w in LABEL_TRUE] + [(w, "LM") for w in LABEL_MIS]:
        names.append(w), ids.append(single(w)), side.append(s)
    n_verdict = len(names)
    for w in CONTROL_WORDS:
        if (i := single(" " + w)) is not None:
            names.append(" " + w), ids.append(i), side.append("C")
    idx = lambda pred: [j for j, n in enumerate(names) if pred(j, n)]  # noqa: E731
    groups = {
        "F_core": idx(lambda j, n: n in FALSE_CORE),
        "T_core": idx(lambda j, n: n in TRUE_CORE),
        "F_all": idx(lambda j, n: side[j] == "F"),
        "T_all": idx(lambda j, n: side[j] == "T"),
        "lab_M": idx(lambda j, n: side[j] == "LM"),
        "lab_T": idx(lambda j, n: side[j] == "LT"),
        "ctrl": idx(lambda j, n: side[j] == "C"),
    }
    assert len(groups["F_core"]) == len(FALSE_CORE) and len(groups["T_core"]) == len(TRUE_CORE)
    return {"names": names, "ids": ids, "side": side, "groups": groups,
            "n_verdict": n_verdict, "group_order": GROUPS}


def aggregate(sel: torch.Tensor, tokset: dict) -> torch.Tensor:
    """[..., n_sel] selected logits -> [..., n_groups] group scores (GROUPS order)."""
    outs = []
    for g in GROUPS:
        x = sel[..., tokset["groups"][g]].float()
        outs.append(x.mean(-1) if GROUP_AGG[g] == "mean" else torch.logsumexp(x, -1))
    return torch.stack(outs, -1)


def claim_token_span(tok, ids: list[int], claim: str) -> tuple[int, int]:
    """[start, end) token indices covering the claim text (a news story's headline)
    inside the prompt."""
    text = tok.decode(ids)
    for label in ("Claim", "Headline"):
        k = text.find(f'{label}: "' + claim.strip())
        if k >= 0:
            break
    assert k >= 0, "claim not found in prompt"
    c0 = k + len(f'{label}: "')
    c1 = c0 + len(claim.strip())
    pos, start, end = 0, None, None
    for i, t in enumerate(ids):
        nxt = pos + len(tok.decode([t]))
        if start is None and nxt > c0:
            start = i
        if nxt >= c1:
            end = i + 1
            break
        pos = nxt
    return start, end


def load_model(device: str = "cuda"):
    """Load the checkpoint with its native class (Qwen3_5ForConditionalGeneration),
    so every tensor name matches; fail loudly if any weight is missing rather than
    run on randomly initialised layers."""
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    hf, info = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map=device, output_loading_info=True
    )
    if info.get("missing_keys"):
        raise RuntimeError(f"missing weights: {sorted(info['missing_keys'])[:10]}")
    print("loaded", type(hf).__name__, "unused checkpoint tensors:", len(info.get("unexpected_keys", [])), flush=True)
    return wrap_hf(hf, tok), tok


def load_lenses(model, names):
    lenses = {}
    for n in names:
        if n == "logitlens":
            lenses[n] = IdentityLens(model.n_layers)
        else:
            lenses[n] = JLens(str(ROOT / LENS_FILES[n]), model.device, name=n)
    return lenses


def _lens_input(model, lens, acts, layer, pos):
    h = acts[layer][pos]
    if layer == model.n_layers - 1:  # final block: J = I, this is the model's output
        return h.float()
    return lens.transport(h, layer)


@torch.no_grad()
def readout(model, lenses, acts, positions, tokset, keep_tokens=False, chunk=2048):
    """Group scores (and optionally per-token verdict logits) for every layer.

    Returns {lens: {"agg": fp16 [n_pos, L, G], "tok": fp16 [n_pos, L, n_verdict]}}.
    """
    sel = torch.as_tensor(tokset["ids"], device=model.device)
    nv = tokset["n_verdict"]
    positions = torch.as_tensor(positions, device=model.device)
    out = {}
    for name, lens in lenses.items():
        agg_layers, tok_layers = [], []
        for layer in range(model.n_layers):
            agg_chunks, tok_chunks = [], []
            for s in range(0, len(positions), chunk):
                pos = positions[s : s + chunk]
                lg = selected_logits(model, normed(model, _lens_input(model, lens, acts, layer, pos)), sel)
                agg_chunks.append(aggregate(lg, tokset).half().cpu())
                if keep_tokens:
                    tok_chunks.append(lg[:, :nv].half().cpu())
            agg_layers.append(torch.cat(agg_chunks))
            if keep_tokens:
                tok_layers.append(torch.cat(tok_chunks))
        rec = {"agg": torch.stack(agg_layers, dim=1)}
        if keep_tokens:
            rec["tok"] = torch.stack(tok_layers, dim=1)
        out[name] = rec
    return out


@torch.no_grad()
def topk_readout(model, lens, acts, positions, layers, tokset):
    """Top-k tokens and full-vocab ranks of the verdict tokens (one lens).

    Returns top_ids int32 [n_pos, n_layers, K], ranks int32 [n_pos, n_layers, n_verdict].
    """
    pos = torch.as_tensor(positions, device=model.device)
    vsel = torch.as_tensor(tokset["ids"][: tokset["n_verdict"]], device=model.device)
    top_ids, ranks = [], []
    for layer in layers:
        lg = full_logits(model, normed(model, _lens_input(model, lens, acts, layer, pos)))
        top_ids.append(lg.topk(TOPK, dim=-1).indices.int().cpu())
        tgt = lg[:, vsel]
        ranks.append(torch.stack([(lg > tgt[:, j : j + 1]).sum(-1) for j in range(tgt.shape[1])], -1).int().cpu())
        del lg
    return torch.stack(top_ids, 1), torch.stack(ranks, 1)


def run_prompt_mode(args, model, tok, lenses, tokset):
    claims = read_jsonl(Path(args.claims))
    out_path = RESULTS_DIR / "jspace" / args.dataset / "prompt_readouts.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = torch.load(out_path, weights_only=False) if out_path.exists() else {}
    # Raw residuals at a few positions for a linear-probe baseline (every 4th layer).
    resid_path = out_path.with_name("prompt_resid.pt")
    resid = torch.load(resid_path, weights_only=False)["data"] if resid_path.exists() else {}
    probe_layers = list(range(0, model.n_layers, 4)) + [model.n_layers - 1]
    all_layers = list(range(model.n_layers))
    t0 = time.time()
    for i, c in enumerate(claims):
        if c["uid"] in results and c["uid"] in resid:
            continue
        rec = {"gold": c["gold"]}
        res_rec = {}
        for mode, thinking in (("think", True), ("nothink", False)):
            ids = prompt_ids(tok, c["claim"], thinking, c.get("evidence"), c.get("evidence_kind"))
            s, e = claim_token_span(tok, ids, c["claim"])
            acts = capture_residuals(model, ids)
            pos = {"last": len(ids) - 1, "claim_last": e - 1}
            for pname, pi in pos.items():
                res_rec[f"{mode}:{pname}"] = torch.stack([acts[l][pi] for l in probe_layers]).half().cpu()
            T = len(ids)
            last = list(range(T - N_LAST, T))
            r_last = readout(model, lenses, acts, last, tokset, keep_tokens=True)
            r_span = readout(model, lenses, acts, list(range(s, e)), tokset, keep_tokens=True)
            top_ids, ranks = topk_readout(model, lenses["jlens"], acts, last, all_layers, tokset)
            rec[mode] = {
                "ids": ids,
                "claim_span": (s, e),
                "last_pos": last,
                "last": r_last,  # lens -> agg [16, L, G], tok [16, L, nv]
                "span_mean": {k: v["agg"].float().mean(0).half() for k, v in r_span.items()},  # [L, G]
                "claim_last": {k: {"agg": v["agg"][-1], "tok": v["tok"][-1]} for k, v in r_span.items()},
                "top_ids": top_ids,  # jlens, [16, L, K]
                "ranks": ranks,  # jlens, [16, L, nv]
            }
            del acts
        results[c["uid"]] = rec
        resid[c["uid"]] = res_rec
        if (i + 1) % 50 == 0:
            torch.save(results, out_path)
            torch.save({"layers": probe_layers, "data": resid}, resid_path)
            el = time.time() - t0
            print(f"[prompt] {i+1}/{len(claims)} {el/60:.1f} min", flush=True)
    torch.save(results, out_path)
    torch.save({"layers": probe_layers, "data": resid}, resid_path)
    print("saved", out_path, len(results), flush=True)


def select_transcripts(args) -> list[dict]:
    """All discordant runs per condition + matched random concordant controls."""
    rng = random.Random(0)
    gen_dir = RESULTS_DIR / "generations" / args.dataset
    chosen = []
    for cond in args.conditions.split(","):
        rows = [r for r in with_final_verdict(read_jsonl(gen_dir / f"{cond}.jsonl")) if r["verdict"] in ("TRUE", "MISLEADING")]
        disc = [r for r in rows if r["verdict"] != r["gold"]]
        conc = [r for r in rows if r["verdict"] == r["gold"]]
        if args.max_per_group and len(disc) > args.max_per_group:
            disc = rng.sample(disc, args.max_per_group)
        ctrl = []  # same number per gold label as the discordant set
        for g in ("TRUE", "MISLEADING"):
            n = sum(1 for r in disc if r["gold"] == g)
            pool = [r for r in conc if r["gold"] == g]
            ctrl += rng.sample(pool, min(n, len(pool)))
        chosen += [{**r, "group": "discordant"} for r in disc]
        chosen += [{**r, "group": "concordant"} for r in ctrl]
    return chosen


def run_transcript_mode(args, model, tok, lenses, tokset):
    out_dir = RESULTS_DIR / "jspace" / args.dataset / "transcripts"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = select_transcripts(args)
    runs.sort(key=lambda r: len(r.get("think_ids", [])))  # short first
    disp_layers = list(range(0, model.n_layers - 1, 2)) + [model.n_layers - 1]
    t0 = time.time()
    print(f"{len(runs)} transcripts selected", flush=True)
    for i, r in enumerate(runs):
        path = out_dir / f"{r['uid']}__{r['condition']}.pt"
        if path.exists():
            continue
        p, th, sf, an = r["prompt_ids"], r.get("think_ids", []), r.get("suffix_ids", []), r["answer_ids"]
        ids = p + th + sf + an
        acts = capture_residuals(model, ids)
        T = len(ids)
        r_all = readout(model, lenses, acts, list(range(T)), tokset)
        stride = max(1, len(th) // args.grid_points)
        grid = sorted(
            set(range(max(0, len(p) - 8), len(p)))
            | set(range(len(p), len(p) + len(th), stride))
            | set(range(max(len(p), len(p) + len(th) - 8), T))
        )
        top_ids, ranks = topk_readout(model, lenses["jlens"], acts, grid, disp_layers, tokset)
        del acts
        torch.save(
            {
                "uid": r["uid"], "condition": r["condition"], "group": r["group"],
                "gold": r["gold"], "verdict": r["verdict"], "verdict_source": r.get("verdict_source"),
                "p_misleading": r.get("p_misleading"),
                "ids": ids, "seg": {"prompt": len(p), "think": len(th), "suffix": len(sf), "answer": len(an)},
                "think_end": r.get("think_end"),
                "agg": {k: v["agg"] for k, v in r_all.items()},  # lens -> [T, L, G]
                "grid_pos": grid, "disp_layers": disp_layers,
                "top_ids": top_ids, "ranks": ranks,
            },
            path,
        )
        if (i + 1) % 10 == 0 or i == len(runs) - 1:
            el = time.time() - t0
            print(f"[transcripts] {i+1}/{len(runs)} {el/60:.1f} min (T={T})", flush=True)
    print("done", len(runs), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prompt", "transcripts"])
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--claims", default=None)
    ap.add_argument("--conditions", default="off,low,medium,high")
    ap.add_argument("--lenses", default="jlens,jpp,logitlens")
    ap.add_argument("--max-per-group", type=int, default=0)
    ap.add_argument("--grid-points", type=int, default=160)
    args = ap.parse_args()
    if args.claims is None:
        args.claims = str(ROOT / "data" / "processed" / f"{args.dataset}_binary.jsonl")

    # TF32 for the fp32 transport matmuls; the transported residual is cast to
    # bf16 before the final norm anyway (as in the reference implementation).
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tok = load_model()
    lenses = load_lenses(model, args.lenses.split(","))
    tokset = build_token_sets(tok)
    meta_path = RESULTS_DIR / "jspace" / args.dataset / "token_sets.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(tokset, ensure_ascii=False, indent=1))
    print("token set:", len(tokset["ids"]), "verdict tokens:", tokset["names"][: tokset["n_verdict"]], flush=True)
    if args.mode == "prompt":
        run_prompt_mode(args, model, tok, lenses, tokset)
    else:
        run_transcript_mode(args, model, tok, lenses, tokset)


if __name__ == "__main__":
    main()
