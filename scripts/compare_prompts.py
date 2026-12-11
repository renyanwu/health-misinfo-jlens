"""FakeHealth prompts 1-3 (Singla et al. 2025, adapted) compared on the same stories, per
reasoning level: paired accuracy test (exact McNemar) and the macro-F1 difference with a
95% paired bootstrap interval (2,000 resamples over stories, as in metrics.py). The metrics
of each prompt are in results/metrics/<dataset>/summary.csv.

Usage: python compare_prompts.py [--datasets fakehealth,fakehealth_p2,fakehealth_p3]
Writes results/metrics/fakehealth_prompts/prompt_mcnemar.csv.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import RESULTS_DIR
from metrics import COND_ORDER, confusion, load_runs, mcnemar, scores


def macro_f1(gold: np.ndarray, pred: np.ndarray) -> float:
    return scores(confusion(gold, pred))["macro_f1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="fakehealth,fakehealth_p2,fakehealth_p3")
    ap.add_argument("--out", default="fakehealth_prompts")
    args = ap.parse_args()
    dss = args.datasets.split(",")
    runs = {ds: load_runs(ds, COND_ORDER) for ds in dss}
    rng = np.random.default_rng(0)
    rows = []
    for c in COND_ORDER:
        tabs = {ds: r[r.condition == c].set_index("uid") for ds, r in runs.items()}
        uids = sorted(set.intersection(*(set(t.index) for t in tabs.values())))
        if not uids:
            continue
        gold = (tabs[dss[0]].loc[uids, "gold"] == "MISLEADING").to_numpy().astype(int)
        pred = {ds: (t.loc[uids, "verdict"] == "MISLEADING").to_numpy().astype(int) for ds, t in tabs.items()}
        boot = [rng.integers(0, len(uids), len(uids)) for _ in range(2000)]
        for i, a in enumerate(dss):
            for b in dss[i + 1:]:
                ca, cb = pred[a] == gold, pred[b] == gold
                diffs = [macro_f1(gold[ix], pred[b][ix]) - macro_f1(gold[ix], pred[a][ix]) for ix in boot]
                fa, fb = macro_f1(gold, pred[a]), macro_f1(gold, pred[b])
                rows.append({"condition": c, "a": a, "b": b, "n": len(uids), "acc_a": ca.mean(), "acc_b": cb.mean(),
                             **mcnemar(ca, cb), "macro_f1_a": fa, "macro_f1_b": fb, "macro_f1_diff": fb - fa,
                             "macro_f1_diff_lo": float(np.percentile(diffs, 2.5)),
                             "macro_f1_diff_hi": float(np.percentile(diffs, 97.5))})
    out = RESULTS_DIR / "metrics" / args.out
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "prompt_mcnemar.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
