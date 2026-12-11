"""Extract J-space (Jacobian-lens) readouts for the health-claim experiments.

Two modes:

  prompt       For every item: run the thinking prompt (ends in "<think>\\n",
               i.e. the state *before any reasoning*) and the no-thinking prompt
               (ends in "</think>\\n\\n", the state right before a direct answer).
               Store the verdict scores at the claim span and the last prompt
               positions, for every layer and lens, the top-k J-lens tokens at the
               last positions, and the raw residual at a few positions (for the
               linear probe of jspace_report.py).

  transcripts  For selected (item, condition) runs (every wrong output + matched
               right ones): replay prompt + thinking + answer and store the verdict
               scores at every position and layer, plus top-k J-lens tokens on a
               strided grid for the per-output pages.

Scores per (position, layer) follow the paper's A.21 recipe: the mean lens logit of
the MISLEADING-type core words (F_core) and of the TRUE-type core words (T_core).
Their difference is the verdict score V of jspace_report.py; differences of logits
equal differences of log-probs, so no full-vocabulary pass is needed.

The Hugging Face copy of the model is loaded here, so the vLLM server must be stopped
first (the two do not fit in memory together).

Usage:
  python jspace_extract.py prompt --dataset fakehealth
  python jspace_extract.py transcripts --dataset fakehealth --lenses jlens
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from common import DATA_DIR, MODEL_DIR, RESULTS_DIR, ROOT, prompt_ids, read_jsonl
from jlens_core import IdentityLens, JLens, capture_residuals, full_logits, normed, selected_logits, wrap_hf

LENS_FILES = {
    "jlens": "models/lenses/qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt",
    "jpp": "models/lenses/qwen3.6-27b/jpp/Salesforce-wikitext/Qwen3.6-27B_jpp_lens.pt",
}

# Core word sets of the verdict score (mean lens logit), fixed before the readouts were inspected.
TRUE_CORE = [" true", " correct", " accurate", " valid", " supported", "正确", "真实"]
FALSE_CORE = [" false", " misleading", " incorrect", " inaccurate", " wrong", " myth", " untrue", "错误", "误导"]
# Further verdict words and the first token of each answer label: only used to highlight
# tokens in the per-output pages of jspace_report.py.
TRUE_WORDS = ["true", "correct", "accurate", "supported", "valid"]
FALSE_WORDS = ["false", "misleading", "incorrect", "inaccurate", "wrong", "myth", "unsupported", "invalid", "untrue",
               "misinformation"]
TRUE_ZH = ["正确", "真实"]
FALSE_ZH = ["错误", "虚假", "误导", "不实"]
LABEL_TRUE = ["TRUE", " TRUE"]
LABEL_MIS = ["M", " MIS"]

N_LAST = 16  # last prompt positions to keep
TOPK = 10
GROUPS = ["F_core", "T_core"]


def build_token_sets(tok) -> dict:
    """Token ids of the verdict words (single-token variants) and of the answer-label
    tokens, and for each score group the indices of its words in that list."""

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
    groups = {"F_core": [j for j, n in enumerate(names) if n in FALSE_CORE],
              "T_core": [j for j, n in enumerate(names) if n in TRUE_CORE]}
    assert len(groups["F_core"]) == len(FALSE_CORE) and len(groups["T_core"]) == len(TRUE_CORE)
    return {"names": names, "ids": ids, "side": side, "groups": groups, "n_verdict": len(names), "group_order": GROUPS}


def claim_token_span(tok, ids: list[int], claim: str) -> tuple[int, int]:
    """[start, end) token indices covering the claim text (a news story's headline)
    inside the prompt."""
    text = tok.decode(ids)
    for label in ("Claim", "Headline"):
        k = text.find(f'{label}: "' + claim.strip())
        if k >= 0:
            break
    else:
        raise ValueError("claim not found in the prompt")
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
    return {n: IdentityLens() if n == "logitlens" else JLens(str(ROOT / LENS_FILES[n]), model.device, name=n)
            for n in names}


def _lens_input(model, lens, acts, layer, pos):
    h = acts[layer][pos]
    if layer == model.n_layers - 1:  # final block: J = I, this is the model's output
        return h.float()
    return lens.transport(h, layer)


@torch.no_grad()
def readout(model, lenses, acts, positions, tokset, chunk=2048):
    """Group scores for every layer: {lens: {"agg": fp16 [n_pos, L, G]}} (G in GROUPS order)."""
    cols = [tokset["groups"][g] for g in GROUPS]
    sel = torch.as_tensor([tokset["ids"][j] for c in cols for j in c], device=model.device)
    bounds = [0]
    for c in cols:
        bounds.append(bounds[-1] + len(c))
    positions = torch.as_tensor(positions, device=model.device)
    out = {}
    for name, lens in lenses.items():
        layers = []
        for layer in range(model.n_layers):
            chunks = []
            for s in range(0, len(positions), chunk):
                pos = positions[s : s + chunk]
                lg = selected_logits(model, normed(model, _lens_input(model, lens, acts, layer, pos)), sel)
                chunks.append(torch.stack([lg[:, a:b].mean(-1) for a, b in zip(bounds[:-1], bounds[1:])], -1).half().cpu())
            layers.append(torch.cat(chunks))
        out[name] = {"agg": torch.stack(layers, dim=1)}
    return out


@torch.no_grad()
def topk_readout(model, lens, acts, positions, layers):
    """Top-k tokens of one lens: int32 [n_pos, n_layers, K]."""
    pos = torch.as_tensor(positions, device=model.device)
    top_ids = []
    for layer in layers:
        lg = full_logits(model, normed(model, _lens_input(model, lens, acts, layer, pos)))
        top_ids.append(lg.topk(TOPK, dim=-1).indices.int().cpu())
        del lg
    return torch.stack(top_ids, 1)


def run_prompt_mode(args, model, tok, lenses, tokset):
    claims = read_jsonl(Path(args.claims))
    out_path = RESULTS_DIR / "jspace" / args.dataset / "prompt_readouts.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = torch.load(out_path, weights_only=False) if out_path.exists() else {}
    # Raw residuals at a few positions for the linear probe (every 4th layer).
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
            r_span = readout(model, lenses, acts, list(range(s, e)), tokset)
            rec[mode] = {
                "ids": ids,
                "claim_span": (s, e),
                "last_pos": last,
                "last": readout(model, lenses, acts, last, tokset),  # lens -> agg [16, L, G]
                "span_mean": {k: v["agg"].float().mean(0).half() for k, v in r_span.items()},  # [L, G]
                "claim_last": {k: {"agg": v["agg"][-1]} for k, v in r_span.items()},
                "top_ids": topk_readout(model, lenses["jlens"], acts, last, all_layers),  # [16, L, K]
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
    """Every wrong output per condition + random right outputs, as many per gold label."""
    rng = random.Random(0)
    gen_dir = RESULTS_DIR / "generations" / args.dataset
    chosen = []
    for cond in args.conditions.split(","):
        rows = read_jsonl(gen_dir / f"{cond}.jsonl")
        disc = [r for r in rows if r["verdict"] != r["gold"]]
        conc = [r for r in rows if r["verdict"] == r["gold"]]
        if args.max_per_group and len(disc) > args.max_per_group:
            disc = rng.sample(disc, args.max_per_group)
        ctrl = []
        for g in ("TRUE", "MISLEADING"):
            n = sum(1 for r in disc if r["gold"] == g)
            pool = [r for r in conc if r["gold"] == g]
            ctrl += rng.sample(pool, min(n, len(pool)))
        chosen += [{**r, "group": "discordant"} for r in disc]
        chosen += [{**r, "group": "concordant"} for r in ctrl]
    return chosen


def run_transcript_mode(args, model, lenses, tokset):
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
        top_ids = topk_readout(model, lenses["jlens"], acts, grid, disp_layers)
        del acts
        torch.save(
            {
                "uid": r["uid"], "condition": r["condition"], "group": r["group"],
                "gold": r["gold"], "verdict": r["verdict"], "p_misleading": r.get("p_misleading"),
                "ids": ids, "seg": {"prompt": len(p), "think": len(th), "suffix": len(sf), "answer": len(an)},
                "think_end": r.get("think_end"),
                "agg": {k: v["agg"] for k, v in r_all.items()},  # lens -> [T, L, G]
                "grid_pos": grid, "disp_layers": disp_layers, "top_ids": top_ids,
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
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--claims", default=None, help="default: data/processed/<dataset>_binary.jsonl")
    ap.add_argument("--conditions", default="off,low,medium,high")
    ap.add_argument("--lenses", default="jlens,jpp,logitlens", help="must include jlens (source of the top tokens)")
    ap.add_argument("--max-per-group", type=int, default=0, help="at most this many wrong outputs per condition (0 = all)")
    ap.add_argument("--grid-points", type=int, default=160)
    args = ap.parse_args()
    if args.claims is None:
        args.claims = str(DATA_DIR / "processed" / f"{args.dataset}_binary.jsonl")
    lens_names = args.lenses.split(",")
    if "jlens" not in lens_names:
        ap.error("--lenses must include jlens")

    # TF32 for the fp32 transport matmuls; the transported residual is cast to
    # bf16 before the final norm anyway (as in the reference implementation).
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tok = load_model()
    lenses = load_lenses(model, lens_names)
    tokset = build_token_sets(tok)
    meta_path = RESULTS_DIR / "jspace" / args.dataset / "token_sets.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(tokset, ensure_ascii=False, indent=1))
    print("verdict tokens:", tokset["names"], flush=True)
    if args.mode == "prompt":
        run_prompt_mode(args, model, tok, lenses, tokset)
    else:
        run_transcript_mode(args, model, lenses, tokset)


if __name__ == "__main__":
    main()
