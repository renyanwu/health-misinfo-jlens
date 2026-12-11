"""Bring the J-space transcripts in line with the structured answers.

run_reanswer.sh redid the answer of every run with structured output (TRUE or
MISLEADING) and kept the free-form runs in results/generations_freeform/. Prompt,
thinking and suffix did not change, so neither did any readout before the answer.
Per dataset this script:

  1. Selects transcripts from the new verdicts with the design of
     jspace_extract.select_transcripts: per condition every discordant run (or a
     uniform random sample of the cap) plus concordant controls, as many per gold
     label as there are discordant runs. Each sample is still uniform but reuses
     the earlier free-form sample as far as possible (see `resample`).
  2. Updates verdict, group and p_misleading of the reused transcripts; where the
     answer tokens changed, it reads out the answer positions again.
  3. Extracts the selected runs that have no transcript, as jspace_extract.py does.
  4. Removes the transcripts that are no longer selected from transcripts/.

transcripts/ is first snapshotted to transcripts_freeform/ with hard links (a file
is only ever replaced, never written into), and report/ is moved to
report_freeform/, so that jspace_report.py writes a new one.

Usage: python jspace_refresh.py scifact:0 checkcovid:100 pubmedqa:100 pubhealthtab:100
       (dataset:cap, the --max-per-group each set was extracted with; 0 = no cap)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import Counter

import numpy as np
import torch

import jspace_extract as jx
from common import LABELS, RESULTS_DIR, read_jsonl, with_final_verdict

CONDITIONS = ["off", "low", "medium", "high"]
GRID_POINTS = 160  # jspace_extract.py --grid-points default, used for every set


def resample(pool: list, n: int, old_pool: set, old_pick: set, rng) -> list:
    """Uniform random n-subset of `pool` that reuses as much of `old_pick` as possible.

    old_pick was a uniform random sample from old_pool. A uniform n-subset of pool
    takes a hypergeometric number m of items from the part shared with old_pool;
    the old sample within that part is itself a uniform subset of it, so taking
    the m items from the old sample first (topping up at random) keeps the draw
    uniform.
    """
    n = min(n, len(pool))
    shared = [k for k in pool if k in old_pool]
    fresh = [k for k in pool if k not in old_pool]
    m = int(rng.hypergeometric(len(shared), len(fresh), n))
    take = lambda xs, j: [xs[i] for i in rng.choice(len(xs), j, replace=False)]  # noqa: E731
    have = [k for k in shared if k in old_pick]
    if m <= len(have):
        out = take(have, m)
    else:
        out = have + take([k for k in shared if k not in old_pick], m - len(have))
    return out + take(fresh, n - m)


def load_runs(path) -> dict:
    """uid -> run with its final verdict (first record per uid)."""
    runs = {}
    for r in with_final_verdict(read_jsonl(path)):
        runs.setdefault(r["uid"], r)
    return runs


def split(runs: dict) -> tuple[list, dict]:
    lab = {u: r for u, r in runs.items() if r["verdict"] in LABELS}
    disc = sorted(u for u, r in lab.items() if r["verdict"] != r["gold"])
    conc = {g: sorted(u for u, r in lab.items() if r["verdict"] == r["gold"] == g) for g in LABELS}
    return disc, conc


def select(ds: str, cap: int, old_group: dict, rng) -> tuple[list[dict], dict]:
    """New transcript set (runs with a "group" field) and per-condition counts."""
    chosen, counts = [], {}
    for cond in CONDITIONS:
        new = load_runs(RESULTS_DIR / "generations" / ds / f"{cond}.jsonl")
        old = load_runs(RESULTS_DIR / "generations_freeform" / ds / f"{cond}.jsonl")
        d_new, c_new = split(new)
        d_old, c_old = split(old)
        pick_d = {u for (u, c), g in old_group.items() if c == cond and g == "discordant"}
        pick_c = {u for (u, c), g in old_group.items() if c == cond and g == "concordant"}
        disc = resample(d_new, cap or len(d_new), set(d_old), pick_d, rng)
        ctrl = []
        for g in LABELS:
            n = sum(new[u]["gold"] == g for u in disc)
            ctrl += resample(c_new[g], n, set(c_old[g]), pick_c, rng)
        chosen += [{**new[u], "group": "discordant"} for u in disc]
        chosen += [{**new[u], "group": "concordant"} for u in ctrl]
        counts[cond] = {"discordant_freeform": len(d_old), "discordant_structured": len(d_new),
                        "changed_verdicts": sum(new[u]["verdict"] != old[u]["verdict"] for u in new if u in old),
                        "selected_discordant": len(disc), "selected_controls": len(ctrl),
                        "reused_selection": sum(u in pick_d for u in disc) + sum(u in pick_c for u in ctrl)}
    return chosen, counts


@torch.no_grad()
def redo_answer(model, lenses, tokset, d: dict, answer_ids: list[int]) -> dict:
    """The transcript with new answer tokens. Readouts before the answer stay (same
    tokens, causal model); the answer positions are read out again, and the token
    grid gets the new answer columns (same grid rule as jspace_extract)."""
    seg = d["seg"]
    P, Tt, S = seg["prompt"], seg["think"], seg["suffix"]
    a0 = P + Tt + S
    ids = d["ids"][:a0] + list(answer_ids)
    T = len(ids)
    acts = jx.capture_residuals(model, ids)
    new_pos = list(range(a0, T))
    agg = {k: v[:a0] for k, v in d["agg"].items()}
    if new_pos:
        r = jx.readout(model, {k: lenses[k] for k in agg}, acts, new_pos, tokset)
        agg = {k: torch.cat([v, r[k]["agg"]]) for k, v in agg.items()}
    stride = max(1, Tt // GRID_POINTS)
    grid = sorted(set(range(max(0, P - 8), P)) | set(range(P, P + Tt, stride)) | set(range(max(P, P + Tt - 8), T)))
    kept = [j for j, p in enumerate(d["grid_pos"]) if p < a0]
    assert [d["grid_pos"][j] for j in kept] == [p for p in grid if p < a0], "grid rule changed"
    top_ids, ranks = d["top_ids"][kept], d["ranks"][kept]
    added = [p for p in grid if p >= a0]
    if added:
        t2, r2 = jx.topk_readout(model, lenses["jlens"], acts, added, d["disp_layers"], tokset)
        top_ids, ranks = torch.cat([top_ids, t2]), torch.cat([ranks, r2])
    del acts
    return {**d, "ids": ids, "seg": {**seg, "answer": len(answer_ids)}, "agg": agg,
            "grid_pos": grid, "top_ids": top_ids, "ranks": ranks}


@torch.no_grad()
def splice_error(model, lenses, tokset, d: dict) -> dict:
    """Max |difference| between a spliced transcript and a full readout of the same
    tokens, before the answer and on it (logit units)."""
    acts = jx.capture_residuals(model, d["ids"])
    full = jx.readout(model, {k: lenses[k] for k in d["agg"]}, acts, list(range(len(d["ids"]))), tokset)
    del acts
    a0 = len(d["ids"]) - d["seg"]["answer"]
    out = {}
    for k, v in d["agg"].items():
        diff = (full[k]["agg"].float() - v.float()).abs()
        out[k] = {"before_answer": float(diff[:a0].max()), "answer": float(diff[a0:].max()) if len(diff) > a0 else 0.0}
    return out


def save(d: dict, path) -> None:
    """Replace the file (new inode), so the hard-linked snapshot keeps the old one."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, path)


def refresh(ds: str, cap: int, model, tok, lenses, tokset, check: int = 0) -> dict:
    """Safe to run again after an interruption: the earlier sample is read from the
    snapshot, and transcripts already refreshed are left as they are."""
    base = RESULTS_DIR / "jspace" / ds
    tdir = base / "transcripts"
    snap = base / "transcripts_freeform"
    if not snap.exists():
        shutil.copytree(tdir, snap, copy_function=os.link)
    if (base / "report").exists() and not (base / "report_freeform").exists():
        (base / "report").rename(base / "report_freeform")
    old_group = {}
    for f in snap.glob("*.pt"):
        d = torch.load(f, weights_only=False, mmap=True)
        old_group[(d["uid"], d["condition"])] = d["group"]
    rng = np.random.default_rng(0)
    chosen, counts = select(ds, cap, old_group, rng)
    stats, todo, checks = Counter(), [], []
    t0 = time.time()
    for i, r in enumerate(sorted(chosen, key=lambda r: len(r.get("think_ids", [])))):
        path = tdir / f"{r['uid']}__{r['condition']}.pt"
        if not path.exists():
            todo.append(r)
            stats["new"] += 1
            continue
        d = torch.load(path, weights_only=False)
        head = r["prompt_ids"] + r.get("think_ids", []) + r.get("suffix_ids", [])
        if len(d["ids"]) - d["seg"]["answer"] != len(head) or d["ids"][: len(head)] != head:
            path.unlink()  # made from other tokens: extract again
            todo.append(r)
            stats["stale"] += 1
            continue
        changed = False
        if d["ids"][len(head):] != r["answer_ids"]:
            d = redo_answer(model, lenses, tokset, d, r["answer_ids"])
            stats["answer_redone"] += 1
            changed = True
            if len(checks) < check:
                checks.append({"uid": r["uid"], "condition": r["condition"], **splice_error(model, lenses, tokset, d)})
                print("splice check", checks[-1], flush=True)
        else:
            stats["same_answer"] += 1
        meta = {"group": r["group"], "verdict": r["verdict"], "verdict_source": r["verdict_source"],
                "p_misleading": r.get("p_misleading")}
        p_old, p_new = d.get("p_misleading"), meta["p_misleading"]
        p_same = p_old == p_new or (p_old is not None and p_new is not None and abs(p_old - p_new) < 1e-6)
        if changed or not p_same or any(d.get(k) != v for k, v in meta.items() if k != "p_misleading"):
            d.update(meta)
            save(d, path)
            stats["rewritten"] += 1
        if (i + 1) % 200 == 0:
            print(f"[{ds}] reused {i+1}/{len(chosen)} {(time.time()-t0)/60:.1f} min", flush=True)
    keep = {f"{r['uid']}__{r['condition']}.pt" for r in chosen}
    for f in tdir.glob("*.pt"):
        if f.name not in keep:
            f.unlink()
            stats["removed"] += 1
    print(f"[{ds}] {dict(stats)}; extracting {len(todo)} new transcripts", flush=True)
    if todo:
        jx.select_transcripts = lambda args: todo
        jx.run_transcript_mode(argparse.Namespace(dataset=ds, grid_points=GRID_POINTS), model, tok, lenses, tokset)
    n_files = len(list(tdir.glob("*.pt")))
    assert n_files == len(chosen), f"{n_files} files for {len(chosen)} selected runs"
    summary = {"dataset": ds, "cap": cap, "selected": len(chosen), "per_condition": counts,
               "files": dict(stats), "splice_checks": checks, "minutes": round((time.time() - t0) / 60, 1)}
    (base / "refresh_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", help="dataset:cap")
    ap.add_argument("--check", type=int, default=2, help="spliced transcripts to compare with a full readout")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True  # as in jspace_extract.main
    model, tok = jx.load_model()
    lenses = jx.load_lenses(model, ["jlens"])  # the transcripts were extracted with --lenses jlens
    tokset = jx.build_token_sets(tok)
    for spec in args.specs:
        ds, cap = spec.split(":")
        saved = json.loads((RESULTS_DIR / "jspace" / ds / "token_sets.json").read_text())
        assert saved["ids"] == tokset["ids"], "token sets differ from the extraction"
        refresh(ds, int(cap), model, tok, lenses, tokset, check=args.check)


if __name__ == "__main__":
    main()
