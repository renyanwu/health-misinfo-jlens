"""Compare the answers to the same claims across runs, per dataset and condition.

  free   results/generations_freeform/  run 1 with its free-form answers (parsed; final
         verdict from common.resolve_verdict)
  run1   results/generations_run1/      run 1 with its answers redone with structured
         output (same prompt, thinking and seed)
  main   results/generations/           the from-scratch run with structured output, same
         per-request seeds as run 1

free vs run1 isolates the answer format (same thinking). run1 vs main shows how far a
rerun with the same seeds reproduces: vLLM is not bitwise deterministic across batches,
so a sampled trace can diverge. Run 1 is compared only where it used the same thinking
budget (off and high; its low and medium budgets were 256 and 512), and datasets without
run 1 (FakeHealth) get the main run's metrics only. Writes results/metrics/<ds>/answer_modes.csv, which also counts the main
run's answers made with structured output (main_structured).

Usage: python compare_answer_modes.py --datasets scifact,checkcovid,pubmedqa,pubhealthtab
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import LABELS, RESULTS_DIR, read_jsonl, with_final_verdict
from metrics import confusion, scores

COND_ORDER = ["off", "low", "medium", "high"]
RUNS = {"free": "generations_freeform", "run1": "generations_run1", "main": "generations"}
SOURCES = ("parsed", "synonym", "fallback", "none")


def first_by_uid(path) -> dict:
    runs = {}
    for r in with_final_verdict(read_jsonl(path)):
        runs.setdefault(r["uid"], r)
    return runs


def compare(ds: str, results_dir: Path) -> pd.DataFrame:
    rows = []
    for c in COND_ORDER:
        paths = {k: results_dir / d / ds / f"{c}.jsonl" for k, d in RUNS.items()}
        runs = {k: first_by_uid(p) for k, p in paths.items() if p.exists()}
        if "main" not in runs:
            continue
        budget = next(iter(runs["main"].values())).get("budget")
        for k in ("free", "run1"):  # run 1 used other low/medium budgets: not the same condition
            if k in runs and next(iter(runs[k].values())).get("budget") != budget:
                del runs[k]
        uids = sorted(set.intersection(*(set(r) for r in runs.values())))
        row = {"condition": c, "n": len(uids),
               "main_structured": sum(runs["main"][u].get("answer_mode") == "choice" for u in uids)}
        for k, rr in runs.items():
            lab = [u for u in uids if rr[u]["verdict"] in LABELS]
            cm = confusion(np.array([rr[u]["gold"] == "MISLEADING" for u in lab], dtype=int),
                           np.array([rr[u]["verdict"] == "MISLEADING" for u in lab], dtype=int))
            s = scores(cm)
            row[f"{k}_n_labelled"] = len(lab)
            row.update({f"{k}_{m}": cm[m] for m in ("fp", "fn")})
            row.update({f"{k}_{m}": s[m] for m in ("precision", "recall", "f1", "accuracy", "pred_misleading_rate")})
        if {"free", "run1"} <= set(runs):  # answer format, same thinking
            free, s1 = runs["free"], runs["run1"]
            changed = {u for u in uids if free[u]["verdict"] != s1[u]["verdict"]}
            row["format_changed"] = len(changed)
            for src in SOURCES:
                row[f"format_changed_{src}"] = sum(u in changed for u in uids if free[u]["verdict_source"] == src)
        if "run1" in runs:  # rerun with the same seeds
            s1, m = runs["run1"], runs["main"]
            row["rerun_same_trace"] = sum(s1[u].get("think_ids", []) == m[u].get("think_ids", []) for u in uids)
            row["rerun_changed"] = sum(s1[u]["verdict"] != m[u]["verdict"] for u in uids)
            row["rerun_changed_same_trace"] = sum(s1[u]["verdict"] != m[u]["verdict"] and
                                                  s1[u].get("think_ids", []) == m[u].get("think_ids", []) for u in uids)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="scifact,checkcovid,pubmedqa,pubhealthtab")
    ap.add_argument("--results-dir", default=None, help="override (testing)")
    args = ap.parse_args()
    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    for ds in args.datasets.split(","):
        df = compare(ds, results_dir)
        if df.empty:
            print(f"{ds}: no runs to compare")
            continue
        out = results_dir / "metrics" / ds / "answer_modes.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        cols = [c for c in df.columns if not c.endswith(("_n_labelled", "pred_misleading_rate"))]
        print(f"== {ds}")
        print(df[cols].round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
