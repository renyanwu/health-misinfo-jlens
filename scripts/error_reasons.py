"""Approximate tagging of the reasons the model gives in its thinking for each
error (FP / FN), per reasoning condition. Keyword heuristics over the model's
own words, so treat the shares as a starting point for manual review, not as
measurements.

Output: results/metrics/<dataset>/error_reasons.csv (per error, tags) and
        results/metrics/<dataset>/error_reasons_summary.csv (share per tag).
"""

from __future__ import annotations

import argparse
import re

import pandas as pd

from common import RESULTS_DIR, read_jsonl, with_final_verdict

TAGS = {
    # the claim's wording itself is treated as the problem
    "wording/typo": r"typo|misspell|poorly (?:phrased|worded)|awkward(?:ly)? (?:phrased|worded)|grammatical(?:ly)? (?:incorrect|error|flawed)|logically (?:flawed|contradict|inconsistent|impossible)|nonsensical|garbled|self-contradict",
    # absolute or overgeneralised statement judged misleading
    "overgeneralization": r"overgeneraliz|over-generaliz|too absolute|absolute (?:statement|claim|terms)|blanket|oversimplif|overstat|sweeping|universally|in all cases",
    # model recalls evidence pointing the other way
    "evidence conflict": r"contradict|opposite|the reverse|actually (?:shows|show|demonstrat|associated)|in fact|refut|inconsistent with (?:the )?(?:evidence|literature)|evidence (?:shows|suggests|indicates) (?:that )?(?:the )?(?:opposite|otherwise)",
    # model says it cannot verify / too specific
    "unverifiable/specific": r"cannot (?:verify|confirm)|can't (?:verify|confirm)|unable to (?:verify|confirm)|not aware of|no (?:widely|well)[- ]known|specific (?:study|paper|number|figure|statistic)|without (?:access|the (?:source|study))|lack of (?:strong |robust )?evidence|insufficient evidence|not (?:well[- ])?established",
    # hedged / mixed evidence
    "mixed/nuanced": r"mixed (?:evidence|results|findings)|nuanc|context[- ]dependent|depends on|controversial|debated|conflicting (?:evidence|results|studies|findings)",
    # no recalled support taken as evidence against the claim
    "absence of evidence": r"not aware of|(?:can't|cannot|don't|do not) (?:recall|remember|find)|no (?:known|established|widely[- ]known|strong|direct|robust|convincing|clear|such) (?:study|studies|evidence|link|association|data|research)|no evidence (?:that|of|for|to)|not (?:a )?(?:well[- ])?(?:established|recognized|documented)",
    # reasoning about the task / dataset / labelling convention rather than the science
    "task meta-reasoning": r"\bdataset\b|these (?:types|kinds) of (?:questions|claims|tasks|assessments)|typical(?:ly)? (?:classified|labeled|labelled|flagged|marked)|standard practice|the safest|\bexam\b|benchmark|the prompt is likely|likely (?:from|testing)",
    # plausibility accepted without verification
    "plausible/consistent": r"plausible|consistent with (?:known|established|current)|aligns with|biologically (?:plausible|reasonable)|well[- ]established|well[- ]documented|widely (?:accepted|recognized)",
}
TAG_RE = {k: re.compile(v, re.I) for k, v in TAGS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    args = ap.parse_args()
    rows = []
    for c in ("low", "medium", "high"):
        p = RESULTS_DIR / "generations" / args.dataset / f"{c}.jsonl"
        if not p.exists():
            continue
        for r in with_final_verdict(read_jsonl(p)):
            v, g = r["verdict"], r["gold"]
            if v not in ("TRUE", "MISLEADING"):
                continue
            status = ("TP" if g == "MISLEADING" else "TN") if v == g else ("FP" if v == "MISLEADING" else "FN")
            text = r.get("think_text", "")
            tags = {k: bool(rx.search(text)) for k, rx in TAG_RE.items()}
            rows.append({"uid": r["uid"], "condition": c, "status": status, "n_think": r.get("n_think_tokens", 0),
                         "think_end": r.get("think_end"), **tags})
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "metrics" / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "error_reasons.csv", index=False)
    summ = df.groupby(["condition", "status"])[list(TAGS)].mean().reset_index()
    summ["n"] = df.groupby(["condition", "status"]).size().values
    summ.to_csv(out / "error_reasons_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
