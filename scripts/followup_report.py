"""Results of the two follow-up runs of 22 Nov 2026 on the FakeHealth stories.

Step 1, graded prompts (fakehealth_g2 / fakehealth_g3): the model rates each of the ten
criteria and gives its overall verdict in one JSON object. Three labels are compared on the
same stories and reasoning level:
  one word   the earlier run of the same prompt that asked for TRUE / MISLEADING only
  overall    the overall verdict inside the graded answer
  counted    FakeHealth's rule on the model's ratings (common.grades_verdict: < 3 stars),
             fixed before the runs
  counted, cv  the same count with the pass mark chosen by 5-fold cross-validation (the
             model rates more leniently than the reviewers); added after seeing the results
and the model's ratings are compared with the reviewers' ratings, criterion by criterion.

Step 2, cut sweep (cut_sweep.py): the answer when the stored high traces are stopped after
0%, 10%, ..., 90% of the thinking and at the low budget; 100% is the stored answer.

Usage: python followup_report.py
Writes results/metrics/fakehealth_prompts/{graded_summary,graded_criteria,cut_sweep_summary}.csv
and figs/cut_sweep.png.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import build_report as br
from common import CONDITIONS, DATA_DIR, GRADE_KEYS, RESULTS_DIR, grades_verdict, read_jsonl
from metrics import bootstrap_ci, confusion, mcnemar, scores

OUT = RESULTS_DIR / "metrics" / "fakehealth_prompts"
LEVELS = ["off", "low", "medium", "high"]
GRADED = {"fakehealth_g2": ("fakehealth_p2", "prompt 2 (criteria)"), "fakehealth_g3": ("fakehealth_p3", "prompt 3 (criteria + notes)")}
SWEEP = {"fakehealth": "Prompt 1 · zero-shot", "fakehealth_p2": "Prompt 2 · + criteria", "fakehealth_p3": "Prompt 3 · + expert notes"}


def load(ds: str, level: str) -> dict:
    path = RESULTS_DIR / "generations" / ds / f"{level}.jsonl"
    out = {}
    for r in (read_jsonl(path) if path.exists() else []):
        out.setdefault(r["uid"], r)
    return out


def label_row(gold: np.ndarray, pred: np.ndarray) -> dict:
    s, ci = scores(confusion(gold, pred)), bootstrap_ci(gold, pred)
    return {"flagged": pred.mean(), **{k: s[k] for k in ("precision", "recall", "f1", "accuracy", "macro_f1")},
            **{f"{k}_{b}": ci[k][i] for k in ("recall", "accuracy", "macro_f1") for i, b in enumerate(("lo", "hi"))}}


def graded() -> None:
    reviews = {f"fakehealth-{r['news_id']}": [c["answer"] for c in r["criteria"]]
               for r in json.loads((DATA_DIR / "raw" / "fakehealth" / "repo" / "dataset" / "reviews" / "HealthStory.json").read_text())}
    rows, crit = [], []
    for ds, (ref_ds, name) in GRADED.items():
        for level in LEVELS:
            g, ref = load(ds, level), load(ref_ds, level)
            uids = [u for u in g if u in ref]
            if not uids:
                continue
            gold = np.array([g[u]["gold"] == "MISLEADING" for u in uids]).astype(int)
            labels = {"one word": np.array([ref[u]["verdict"] == "MISLEADING" for u in uids]).astype(int),
                      "overall": np.array([g[u]["overall"] == "MISLEADING" for u in uids]).astype(int),
                      "counted": np.array([grades_verdict(g[u]["grades"]) == "MISLEADING" for u in uids]).astype(int)}
            sat = np.array([[g[u]["grades"][k] == "Satisfactory" for k in GRADE_KEYS] for u in uids])
            unsat = np.array([[g[u]["grades"][k] == "Not Satisfactory" for k in GRADE_KEYS] for u in uids])
            share = np.where(sat.sum(1) + unsat.sum(1) > 0, sat.sum(1) / np.maximum(1, sat.sum(1) + unsat.sum(1)), 1.0)
            cv = np.zeros(len(uids), int)  # pass mark on the share of applicable criteria not satisfied
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(share, gold):
                cands = np.unique(share[tr])
                cut = cands[int(np.argmax([((share[tr] <= c) == gold[tr]).mean() for c in cands]))]
                cv[te] = share[te] <= cut
            labels["counted, cv"] = cv
            for lab, pred in labels.items():
                extra = {}
                if lab != "one word":
                    m = mcnemar(labels["one word"] == gold, pred == gold)
                    extra = {"vs_one_word_only_one_word_right": m["a_only_correct"], "vs_one_word_only_this_right": m["b_only_correct"],
                             "vs_one_word_p": m["p_value"]}
                if lab == "counted":
                    extra["auc_share_not_satisfied"] = roc_auc_score(gold, 1 - share)
                    extra["not_satisfactory_per_story"] = unsat.sum(1).mean()
                    extra["overall_true_when_counted_misleading"] = (labels["overall"][pred == 1] == 0).mean() if pred.any() else np.nan
                rows.append({"prompt": name, "level": level, "label": lab, "n": len(uids), **label_row(gold, pred), **extra})
            for i, k in enumerate(GRADE_KEYS):
                pairs = [(reviews[u][i], g[u]["grades"][k]) for u in uids if len(reviews[u]) == 10 and reviews[u][i]]
                rv = np.array([a for a, _ in pairs])
                md = np.array([b for _, b in pairs])
                crit.append({"prompt": name, "level": level, "criterion": i + 1, "n": len(pairs),
                             "reviewers_not_satisfactory": (rv == "Not Satisfactory").mean(),
                             "model_not_satisfactory": (md == "Not Satisfactory").mean(),
                             "reviewers_not_applicable": (rv == "Not Applicable").mean(),
                             "model_not_applicable": (md == "Not Applicable").mean(),
                             "same_rating": (rv == md).mean(),
                             "reviewer_fails_also_failed_by_model": (md[rv == "Not Satisfactory"] == "Not Satisfactory").mean(),
                             "reviewer_passes_failed_by_model": (md[rv == "Satisfactory"] == "Not Satisfactory").mean()})
    if not rows:
        print("no graded runs yet")
        return
    d, c = pd.DataFrame(rows), pd.DataFrame(crit)
    d.to_csv(OUT / "graded_summary.csv", index=False)
    c.to_csv(OUT / "graded_criteria.csv", index=False)
    show = ["prompt", "level", "label", "n", "flagged", "precision", "recall", "f1", "accuracy", "macro_f1", "vs_one_word_p"]
    print(d[show].round(3).to_string(index=False))
    x = d[d.label == "counted"]
    print(x[["prompt", "level", "auc_share_not_satisfied", "not_satisfactory_per_story", "overall_true_when_counted_misleading"]].round(3).to_string(index=False))
    for (p, lv), g_ in c.groupby(["prompt", "level"], sort=False):
        print(f"\n{p}, {lv}: ratings per criterion (reviewers vs model)")
        print(g_.drop(columns=["prompt", "level"]).round(2).to_string(index=False))


def cut_sweep() -> None:
    rows = []
    for ds in SWEEP:
        path = RESULTS_DIR / "generations" / ds / "cut_sweep.jsonl"
        if not path.exists():
            continue
        d = pd.DataFrame(read_jsonl(path)).drop_duplicates(["uid", "point"])
        full = pd.DataFrame([{"uid": u, "gold": r["gold"], "point": "1.0", "verdict": r["verdict"], "p_misleading": r.get("p_misleading")}
                             for u, r in load(ds, "high").items() if u in set(d.uid)])
        low = load(ds, "low")
        d = pd.concat([d, full], ignore_index=True)
        for point, g in d.groupby("point"):
            gold = (g.gold == "MISLEADING").to_numpy().astype(int)
            pred = (g.verdict == "MISLEADING").to_numpy().astype(int)
            s = scores(confusion(gold, pred))
            p = g.p_misleading.astype(float)
            rows.append({"dataset": ds, "point": point, "n": len(g), "flagged": pred.mean(), "mean_p_misleading": p.mean(),
                         "recall": s["recall"], "fp_rate": s["fpr"], "precision": s["precision"], "accuracy": s["accuracy"],
                         "auc_p_misleading": roc_auc_score(gold, p.fillna(0.5)) if len(set(gold)) == 2 else np.nan,
                         "flagged_low_same_stories": np.mean([low[u]["verdict"] == "MISLEADING" for u in g.uid if u in low])
                         if point == str(CONDITIONS["low"]["budget"]) else np.nan})
    if not rows:
        print("no cut sweep yet")
        return
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "cut_sweep_summary.csv", index=False)
    print(s.round(3).to_string(index=False))
    th = br.THEMES["light"]
    fig, axes = br.new_fig(th, 7.2, 2.6, ncols=len(SWEEP), sharey=True)
    for ax, (ds, title) in zip(axes[0], SWEEP.items()):
        x = s[(s.dataset == ds) & (s.point != str(CONDITIONS["low"]["budget"]))].assign(f=lambda t: t.point.astype(float)).sort_values("f")
        if x.empty:
            continue
        ax.axhline(0.41, color=th["muted"], lw=0.8, ls=(0, (2, 2)))
        for key, col, lab in (("recall", th["true"], "misleading stories flagged (recall)"), ("flagged", th["ref"], "all stories flagged"),
                              ("fp_rate", th["mis"], "good stories flagged (false alarms)")):
            ax.plot(100 * x.f, x[key], color=col, lw=1.6, marker="o", ms=3.5, label=lab)
        ax.set_title(title, fontsize=7.8, loc="left")
        ax.set_xlabel("thinking kept before the forced answer (%)", fontsize=6.8)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=6.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0, 0].set_ylabel("share answered MISLEADING", fontsize=7)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=6.8, labelcolor=th["ink2"])
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figs" / "cut_sweep.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    graded()
    print()
    cut_sweep()
