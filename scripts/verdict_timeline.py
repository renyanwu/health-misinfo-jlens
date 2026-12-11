"""Where in the thinking does the model state an overall verdict, and does it keep it?

A verdict statement is an upper-case label after a cue ("Decision:", "classified as", "go with",
"Output:", ...). Restatements of the task ("TRUE or MISLEADING") and conditionals ("if it's
MISLEADING") are skipped. In uncut traces the last statement equals the structured answer in
99.8-100% of cases.

Low differs from medium/high only by the cut at 1,024 tokens, so comparing the forced answers of
low traces with how uncut traces end shows what the cut does.

Usage: python verdict_timeline.py
Writes results/metrics/fakehealth_prompts/verdict_timeline.csv.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from common import CONDITIONS, MODEL_DIR, RESULTS_DIR, read_jsonl

CUE = re.compile(
    r"(?:(?:final answer|final decision|final output|final response|final|decision|conclusion|result|response|output|answer|"
    r"verdict|classification|judgment|determination)(?:\s+generation)?\]?\s*(?:is|should be|stands)?\s*[:=\-–>→\s]*"
    r"|(?:classif\w+ as|go with|stick with|will output|i'll output|lean(?:s|ing)? towards?|points? to|"
    r"is (?:definitely|definitively|clearly|indeed|likely|probably)|it is|it's|story is|this is|therefore,?|thus,?|hence,?)\s+)"
    r"[\"'*`\[\(]*\s*(TRUE|MISLEADING)\b(?!\s*(?:or\b|vs\b|/|\((?:accurate|false)|\.\.\.\s*or))", re.I)
HYPOTHETICAL = re.compile(r"\b(if|whether|would|could|might|unless|when|or)\b[^.\n]{0,25}$", re.I)


def statements(tok, think_ids):
    """Verdict statements as (token index, label)."""
    text, starts = "", []
    for t in think_ids:
        starts.append(len(text))
        text += tok.decode([t])
    out = []
    for m in CUE.finditer(text):
        label = m.group(1)
        if label != label.upper() or HYPOTHETICAL.search(text[max(0, m.start() - 40):m.start()]):
            continue
        out.append((int(np.searchsorted(starts, m.start(1), side="right") - 1), label))
    return out


def main() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    low = CONDITIONS["low"]["budget"]
    rows = []
    for ds in ("fakehealth", "fakehealth_p2", "fakehealth_p3"):
        for c in ("low", "medium", "high"):
            for r in read_jsonl(RESULTS_DIR / "generations" / ds / f"{c}.jsonl"):
                st = statements(tok, r["think_ids"])
                before = [s for s in st if s[0] < low]
                rows.append({"prompt": ds, "level": c, "uid": r["uid"], "gold": r["gold"], "answer": r["verdict"],
                             "n_think": len(r["think_ids"]), "cut": len(r["think_ids"]) >= CONDITIONS[c]["budget"],
                             "first": st[0][1] if st else "none", "first_token": st[0][0] if st else np.nan,
                             "at_low_budget": before[-1][1] if before else "none", "last": st[-1][1] if st else "none"})
    d = pd.DataFrame(rows)
    out = RESULTS_DIR / "metrics" / "fakehealth_prompts"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "verdict_timeline.csv", index=False)
    for ds, g in d.groupby("prompt"):
        h = g[g.level == "high"]
        lo = g[(g.level == "low") & g.cut]
        un_h, un_l, dec_l = h[h.at_low_budget == "none"], lo[lo["last"] == "none"], lo[lo["last"] != "none"]
        print(f"{ds}: high first statement = answer {(h['first'] == h.answer).mean():.1%}, first at token "
              f"{h.first_token.median():.0f} of {h.n_think.median():.0f}; undecided at {low}: {len(un_h) / len(h):.0%}, "
              f"they end MIS {(un_h.answer == 'MISLEADING').mean():.0%} | low cut {len(lo)}: undecided {len(un_l) / len(lo):.0%}, "
              f"forced MIS {(un_l.answer == 'MISLEADING').mean():.0%}; decided keep verdict {(dec_l['last'] == dec_l.answer).mean():.0%}")


if __name__ == "__main__":
    main()
