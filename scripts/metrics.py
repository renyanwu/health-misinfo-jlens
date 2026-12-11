"""Task 1 + Task 3: classification metrics per reasoning condition, and the
false-positive / false-negative breakdown.

Positive class = MISLEADING.
  FP = model says MISLEADING, ground truth TRUE   (true claim flagged)
  FN = model says TRUE, ground truth MISLEADING   (misinformation missed)

Outputs (results/metrics/<dataset>/):
  summary.csv / summary.json     metrics with 95% bootstrap CIs
  mcnemar.csv                    paired accuracy tests between conditions
  by_thinking_length.csv         accuracy by how long the model thinks when unconstrained
  truncation.csv                 traces that ended on their own vs traces cut at the budget
  status_by_condition.csv        TP / FP / FN / TN of every item in every condition
  transitions.csv                how each item's status changes off->low->medium->high
  persistence.json               items wrong in every condition, in none, only without thinking
  errors_<condition>.csv         every FP/FN with claim text and confidence
  feature_error_rates.csv        FP/FN rates by simple claim features
  calibration.json               reliability-curve data + ECE/Brier/AUC
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from common import DATA_DIR, LABELS, RESULTS_DIR, read_jsonl

COND_ORDER = ["off", "low", "medium", "high"]


def load_runs(dataset: str, conditions: list[str]) -> pd.DataFrame:
    gen_dir = RESULTS_DIR / "generations" / dataset
    claims = {r["uid"]: r for r in read_jsonl(DATA_DIR / "processed" / f"{dataset}_binary.jsonl")}
    rows = []
    for c in conditions:
        path = gen_dir / f"{c}.jsonl"
        if not path.exists():
            continue
        seen = set()
        for r in read_jsonl(path):
            if r["uid"] in seen or r["uid"] not in claims:
                continue
            if r["verdict"] not in LABELS:
                raise ValueError(f"{path}: the answer of {r['uid']} is not a label ({r['verdict']!r})")
            seen.add(r["uid"])
            rows.append(
                {
                    "uid": r["uid"],
                    "condition": c,
                    "gold": r["gold"],
                    "verdict": r["verdict"],
                    "p_misleading": r.get("p_misleading", np.nan),
                    "n_think": r.get("n_think_tokens", 0),
                    "think_end": r.get("think_end", "none"),
                    "claim": r["claim"],
                    **{k: claims[r["uid"]].get(k) for k in ("claim_source", "split")},
                }
            )
    df = pd.DataFrame(rows)
    df["condition"] = pd.Categorical(df["condition"], [c for c in COND_ORDER if c in conditions], ordered=True)
    return df


def confusion(gold: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (gold == 1)).sum())
    fp = int(((pred == 1) & (gold == 0)).sum())
    fn = int(((pred == 0) & (gold == 1)).sum())
    tn = int(((pred == 0) & (gold == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def scores(cm: dict) -> dict:
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    n = tp + fp + fn + tn
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    spec, npv = div(tn, tn + fp), div(tn, tn + fn)
    f1 = div(2 * prec * rec, prec + rec) if not math.isnan(prec + rec) else float("nan")
    f1_true = div(2 * npv * spec, npv + spec) if not math.isnan(npv + spec) else float("nan")
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,  # recall of TRUE claims
        "precision_true": npv,
        "f1_true": f1_true,
        "macro_f1": (f1 + f1_true) / 2,
        "accuracy": div(tp + tn, n),
        "balanced_accuracy": (rec + spec) / 2,
        "mcc": div(tp * tn - fp * fn, mcc_den),
        "fpr": div(fp, fp + tn),
        "fnr": div(fn, fn + tp),
        "pred_misleading_rate": div(tp + fp, n),
    }


def bootstrap_ci(gold, pred, n_boot=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(gold)
    samples = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        s = scores(confusion(gold[idx], pred[idx]))
        for k, v in s.items():
            samples.setdefault(k, []).append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in samples.items()}


def ece(probs: np.ndarray, gold: np.ndarray, n_bins: int = 10) -> tuple[float, list]:
    """ECE of the confidence in the predicted label; returns (ece, bins)."""
    pred = (probs >= 0.5).astype(int)
    conf = np.where(pred == 1, probs, 1 - probs)
    correct = (pred == gold).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    total, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if m.sum() == 0:
            continue
        acc, cf = correct[m].mean(), conf[m].mean()
        total += m.sum() / len(conf) * abs(acc - cf)
        bins.append({"lo": lo, "hi": hi, "n": int(m.sum()), "accuracy": acc, "confidence": cf})
    return float(total), bins


NEG_RE = re.compile(r"\b(not|no|never|none|cannot|can't|doesn't|does not|don't|do not|isn't|is not|aren't|without|lack|lacks|fail|fails|unrelated)\b", re.I)
NUM_RE = re.compile(r"\d")
DIR_RE = re.compile(r"\b(increase[sd]?|decrease[sd]?|reduce[sd]?|higher|lower|more|less|greater|fewer|improve[sd]?|worsen[s]?|raise[sd]?|elevated?)\b", re.I)
HEDGE_RE = re.compile(r"\b(may|might|can|could|associated|linked|correlat\w*)\b", re.I)


def claim_features(claim: str) -> dict:
    n_words = len(claim.split())
    return {
        "negation": bool(NEG_RE.search(claim)),
        "has_number": bool(NUM_RE.search(claim)),
        "directional": bool(DIR_RE.search(claim)),
        "hedged": bool(HEDGE_RE.search(claim)),
        "long_claim": n_words > 15,
    }


def mcnemar(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    b = int((a_correct & ~b_correct).sum())  # a right, b wrong
    c = int((~a_correct & b_correct).sum())  # a wrong, b right
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--conditions", default="off,low,medium,high")
    ap.add_argument("--results-dir", default=None, help="override (testing)")
    args = ap.parse_args()
    global RESULTS_DIR
    if args.results_dir:
        RESULTS_DIR = Path(args.results_dir)
    conds = args.conditions.split(",")
    out = RESULTS_DIR / "metrics" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    df = load_runs(args.dataset, conds)
    conds = [c for c in conds if c in set(df["condition"].astype(str))]

    # ---------------- Task 1: metrics per condition -----------------
    summary = []
    calib = {}
    for c in conds:
        d = df[df.condition == c]
        gold = (d.gold == "MISLEADING").astype(int).to_numpy()
        pred = (d.verdict == "MISLEADING").astype(int).to_numpy()
        cm = confusion(gold, pred)
        s = scores(cm)
        ci = bootstrap_ci(gold, pred)
        row = {"condition": c, "n": len(d), **cm, **s}
        for k in ("precision", "recall", "f1", "accuracy", "balanced_accuracy", "macro_f1", "specificity"):
            row[f"{k}_lo"], row[f"{k}_hi"] = ci[k]
        # sensitivity check: the more likely label token instead of the sampled answer
        pm = d.p_misleading.to_numpy(dtype=float)
        okp = ~np.isnan(pm)
        cma = confusion((d.gold[okp] == "MISLEADING").to_numpy(int), (pm[okp] >= 0.5).astype(int))
        s3 = scores(cma)
        for k in ("precision", "recall", "f1", "accuracy"):
            row[f"{k}_argmax"] = s3[k]
        row["fp_argmax"], row["fn_argmax"] = cma["fp"], cma["fn"]
        th = d["n_think"].to_numpy()
        row["think_tokens_mean"] = float(th.mean())
        row["think_tokens_median"] = float(np.median(th))
        row["think_tokens_p90"] = float(np.percentile(th, 90))
        row["budget_hit_rate"] = float((d.think_end == "budget").mean()) if c != "off" else 0.0
        probs, ok = pm, okp
        if ok.sum() > 10 and len(set(gold[ok])) == 2:
            e, bins = ece(probs[ok], gold[ok])
            row["auc_p_misleading"] = float(roc_auc_score(gold[ok], probs[ok]))
            row["brier"] = float(np.mean((probs[ok] - gold[ok]) ** 2))
            row["ece"] = e
            conf = np.where(pred == 1, probs, 1 - probs)
            for name, m in (("tp", (pred == 1) & (gold == 1)), ("fp", (pred == 1) & (gold == 0)),
                            ("fn", (pred == 0) & (gold == 1)), ("tn", (pred == 0) & (gold == 0))):
                mm = m & ok
                row[f"conf_{name}"] = float(conf[mm].mean()) if mm.any() else float("nan")
                row[f"highconf_{name}"] = int((conf[mm] >= 0.9).sum()) if mm.any() else 0
            calib[c] = {"ece": e, "bins": bins}
        summary.append(row)
    summ = pd.DataFrame(summary)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "calibration.json").write_text(json.dumps(calib, indent=1, default=float))

    # ---------------- where reasoning helps or hurts -----------------
    # Bins of the high-budget trace length (how long the model deliberates when unconstrained, a
    # difficulty proxy), and for budgeted conditions whether the trace ended on its own or was cut.
    if "high" in conds:
        hl = df[df.condition == "high"].set_index("uid")["n_think"]
        bins = [(0, 800), (800, 1100), (1100, 1500), (1500, None)]
        brows = []
        for lo, hi in bins:
            us = hl[(hl >= lo) & ((hl < hi) if hi else True)].index
            if not len(us):
                continue
            row = {"high_thinking_tokens": f"{lo}–{hi}" if hi else f"≥ {lo}", "claims": len(us)}
            for c in conds:
                d = df[(df.condition == c) & df.uid.isin(us)]
                row[f"acc_{c}"] = float((d.verdict == d.gold).mean())
                row[f"flag_{c}"] = float((d.verdict == "MISLEADING").mean())
            row["gold_misleading"] = float((df[(df.condition == "high") & df.uid.isin(us)].gold == "MISLEADING").mean())
            brows.append(row)
        pd.DataFrame(brows).to_csv(out / "by_thinking_length.csv", index=False)
    trows = []
    for c in conds:
        d = df[(df.condition == c) & df.think_end.isin(["natural", "budget"])]
        if min((d.think_end == "natural").sum(), (d.think_end == "budget").sum()) < 10:
            continue  # only conditions where both endings occur
        for end in ("natural", "budget"):
            us = d[d.think_end == end].uid
            if len(us) < 10:
                continue
            row = {"condition": c, "thinking": "ended on its own" if end == "natural" else "cut at the budget", "claims": len(us)}
            for c2 in conds:
                d2 = df[(df.condition == c2) & df.uid.isin(us)]
                row[f"acc_{c2}"] = float((d2.verdict == d2.gold).mean())
                row[f"flag_{c2}"] = float((d2.verdict == "MISLEADING").mean())
            trows.append(row)
    cols = ["condition", "thinking", "claims"] + [f"{k}_{c}" for c in conds for k in ("acc", "flag")]
    pd.DataFrame(trows, columns=cols).to_csv(out / "truncation.csv", index=False)  # empty when no level has both endings

    # ---------------- paired tests -----------------
    wide = df.pivot(index="uid", columns="condition", values="verdict")
    gold_by_uid = df.drop_duplicates("uid").set_index("uid")["gold"]
    wide = wide.dropna()
    correct = {c: (wide[c] == gold_by_uid.loc[wide.index]).to_numpy() for c in conds}
    tests = []
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            tests.append({"a": a, "b": b, "acc_a": correct[a].mean(), "acc_b": correct[b].mean(), **mcnemar(correct[a], correct[b])})
    pd.DataFrame(tests, columns=["a", "b", "acc_a", "acc_b", "a_only_correct", "b_only_correct", "p_value"]).to_csv(out / "mcnemar.csv", index=False)

    # ---------------- Task 3: FP / FN breakdown -----------------
    def status(v, g):
        if v == g:
            return "TP" if g == "MISLEADING" else "TN"
        return "FP" if v == "MISLEADING" else "FN"

    df["status"] = [status(v, g) for v, g in zip(df.verdict, df.gold)]
    st = df.pivot(index="uid", columns="condition", values="status").dropna()
    st.to_csv(out / "status_by_condition.csv")
    trans = []
    for a, b in zip(conds[:-1], conds[1:]):
        tab = pd.crosstab(st[a], st[b])
        for sa in tab.index:
            for sb in tab.columns:
                trans.append({"from": a, "to": b, "status_from": sa, "status_to": sb, "n": int(tab.loc[sa, sb])})
    pd.DataFrame(trans, columns=["from", "to", "status_from", "status_to", "n"]).to_csv(out / "transitions.csv", index=False)

    # error persistence across all conditions
    err = st.isin(["FP", "FN"])
    persist = {
        "wrong_in_all": int(err.all(axis=1).sum()),
        "wrong_in_none": int((~err).all(axis=1).sum()),
        "wrong_only_off": int((err["off"] & ~err.drop(columns="off").any(axis=1)).sum()) if "off" in st else None,
        "right_only_off": int((~err["off"] & err.drop(columns="off").all(axis=1)).sum()) if "off" in st else None,
        "n_claims": int(len(st)),
    }
    (out / "persistence.json").write_text(json.dumps(persist, indent=1))

    feats = pd.DataFrame([claim_features(c) for c in df.claim], index=df.index)
    dff = pd.concat([df, feats], axis=1)
    frows = []
    for c in conds:
        d = dff[dff.condition == c]
        for f in feats.columns:
            for val in (True, False):
                m = d[f] == val
                t_claims = d[m & (d.gold == "TRUE")]
                m_claims = d[m & (d.gold == "MISLEADING")]
                frows.append({
                    "condition": c, "feature": f, "value": val,
                    "n_true_claims": len(t_claims), "fp_rate": (t_claims.status == "FP").mean() if len(t_claims) else np.nan,
                    "n_misleading_claims": len(m_claims), "fn_rate": (m_claims.status == "FN").mean() if len(m_claims) else np.nan,
                })
        if "claim_source" in d and d.claim_source.notna().any():
            for val in d.claim_source.dropna().unique():
                m = d.claim_source == val
                t_claims, m_claims = d[m & (d.gold == "TRUE")], d[m & (d.gold == "MISLEADING")]
                frows.append({
                    "condition": c, "feature": "claim_source", "value": val,
                    "n_true_claims": len(t_claims), "fp_rate": (t_claims.status == "FP").mean() if len(t_claims) else np.nan,
                    "n_misleading_claims": len(m_claims), "fn_rate": (m_claims.status == "FN").mean() if len(m_claims) else np.nan,
                })
    pd.DataFrame(frows).to_csv(out / "feature_error_rates.csv", index=False)

    for c in conds:
        e = df[(df.condition == c) & df.status.isin(["FP", "FN"])].copy()
        e["confidence"] = np.where(e.verdict == "MISLEADING", e.p_misleading, 1 - e.p_misleading)
        e.sort_values(["status", "confidence"], ascending=[True, False])[
            ["uid", "status", "gold", "verdict", "confidence", "n_think", "think_end", "claim"]
        ].to_csv(out / f"errors_{c}.csv", index=False)

    print(summ[["condition", "n", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "accuracy",
                "macro_f1", "think_tokens_mean", "budget_hit_rate"]].to_string(index=False))
    print(json.dumps(persist))


if __name__ == "__main__":
    main()
