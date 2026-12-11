"""Shared definitions for the health-claim experiments (prompt, conditions, parsing).

Everything that must be identical between the generation run (vLLM) and the
J-lens analysis (HF transformers) lives here, so both sides build exactly the
same token sequences.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "Qwen3.6-27B"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

LABELS = ("TRUE", "MISLEADING")
POSITIVE = "MISLEADING"  # precision/recall are reported for the misleading class

PROMPT_TEMPLATE = (
    "Assess the following health claim.\n\n"
    'Claim: "{claim}"\n\n'
    "Based on your knowledge of the scientific and medical evidence, is this claim "
    "TRUE (accurate and consistent with the evidence) or MISLEADING (false, "
    "inaccurate, or contradicted by the evidence)?\n\n"
    "Respond with exactly one word: TRUE or MISLEADING."
)

# Evidence-conditioned variant (PubHealthTab: each claim with its evidence table).
# Same wording, with the evidence placed after the claim, so the claim tokens are
# read before the evidence and the last prompt token after it.
EVIDENCE_PROMPT_TEMPLATE = (
    "Assess the following health claim against the table below.\n\n"
    'Claim: "{claim}"\n\n'
    "Table:\n{evidence}\n\n"
    "Based on the table, is this claim TRUE (accurate and consistent with the table) or "
    "MISLEADING (false, inaccurate, or contradicted by the table)?\n\n"
    "Respond with exactly one word: TRUE or MISLEADING."
)

# News stories (FakeHealth HealthStory, evidence_kind "news"): the story is judged as a
# whole. Its headline takes the place of the claim, so the headline tokens are read
# before the story. MISLEADING also covers exaggeration and missing information,
# because HealthNewsReview rated the stories on reporting criteria (costs, benefits,
# harms, quality of evidence, ...), not on whether one claim is true.
NEWS_PROMPT_TEMPLATE = (
    "Assess the following health news story.\n\n"
    'Headline: "{claim}"\n\n'
    "Story:\n{evidence}\n\n"
    "Based on the story and your knowledge of the scientific and medical evidence, is this story "
    "TRUE (accurate and consistent with the evidence) or MISLEADING (false, inaccurate, exaggerated, "
    "or missing information a reader needs to judge the claims)?\n\n"
    "Respond with exactly one word: TRUE or MISLEADING."
)

# Prompts 2 and 3 of Singla et al. ("How can the internal workings of publicly available
# LLMs lead to differences in judging health information", 2025), adapted: the news
# prompt above plus the experts' ten review criteria (prompt 2, evidence_kind
# "news_criteria"), and for four of them a summary of the experts' notes on stories that
# failed the criterion (prompt 3, "news_feedback"). The answer stays one structured word.
STORY_CRITERIA = [  # HealthNewsReview questions for news stories, as in the FakeHealth reviews
    "Does the story adequately discuss the costs of the intervention?",
    "Does the story adequately quantify the benefits of the treatment/test/product/procedure?",
    "Does the story adequately explain/quantify the harms of the intervention?",
    "Does the story seem to grasp the quality of the evidence?",
    "Does the story commit disease-mongering?",
    "Does the story use independent sources and identify conflicts of interest?",
    "Does the story compare the new approach with existing alternatives?",
    "Does the story establish the availability of the treatment/test/product/procedure?",
    "Does the story establish the true novelty of the approach?",
    "Does the story appear to rely solely or largely on a news release?",
]
# Written by fakehealth_feedback.py from three-star stories, which are not in the evaluated set.
FEEDBACK_FILE = DATA_DIR / "interim" / "fakehealth_feedback_summaries.json"

NEWS_GUIDED_TEMPLATE = (
    "Assess the following health news story.\n\n"
    'Headline: "{claim}"\n\n'
    "Story:\n{evidence}\n\n"
    "{guidance}\n\n"
    "Based on these criteria, the story and your knowledge of the scientific and medical evidence, is "
    "this story TRUE (accurate and consistent with the evidence) or MISLEADING (false, inaccurate, "
    "exaggerated, or missing information a reader needs to judge the claims)?\n\n"
    "Respond with exactly one word: TRUE or MISLEADING."
)


# Graded variant of prompts 2 and 3 (22 Nov 2026, evidence_kind "news_graded" /
# "news_graded_feedback"): the model rates each criterion as the reviewers did and then
# gives its overall verdict; the answer is one structured JSON object (GRADE_SCHEMA).
# The story's label is then counted from the ratings (grades_verdict), so the model's
# closing judgement cannot outweigh the criteria it marked as not met.
GRADED_KINDS = ("news_graded", "news_graded_feedback")
GRADES = ("Satisfactory", "Not Satisfactory", "Not Applicable")
GRADE_KEYS = [f"criterion_{i}" for i in range(1, 11)]
GRADE_SCHEMA = {
    "type": "object",
    "properties": {**{k: {"type": "string", "enum": list(GRADES)} for k in GRADE_KEYS},
                   "overall": {"type": "string", "enum": list(LABELS)}},
    "required": GRADE_KEYS + ["overall"],
    "additionalProperties": False,
}
NEWS_GRADED_TEMPLATE = (
    "Assess the following health news story.\n\n"
    'Headline: "{claim}"\n\n'
    "Story:\n{evidence}\n\n"
    "{guidance}\n\n"
    "Based on the story and your knowledge of the scientific and medical evidence, rate the story on each of "
    "the ten criteria: Satisfactory (the criterion is met), Not Satisfactory (it is not met) or Not Applicable "
    "(the criterion does not apply to this story). Then give your overall verdict: is this story TRUE (accurate "
    "and consistent with the evidence) or MISLEADING (false, inaccurate, exaggerated, or missing information a "
    "reader needs to judge the claims)?\n\n"
    'Respond with a JSON object with the keys "criterion_1" to "criterion_10" (one rating each) and "overall" '
    "(TRUE or MISLEADING)."
)


def grades_stars(grades: dict) -> int:
    """HealthNewsReview's star rating from ten ratings: the share of applicable criteria that
    are Satisfactory, in fifths, rounded up (0 of 10 -> 0 stars, 1-2 -> 1, 3-4 -> 2, 5-6 -> 3,
    7-8 -> 4, 9-10 -> 5). This rule reproduces the reviewers' own stars from their ratings.
    Nothing applicable counts as nothing failed (5 stars)."""
    vals = [grades[k] for k in GRADE_KEYS]
    sat, unsat = vals.count("Satisfactory"), vals.count("Not Satisfactory")
    if sat + unsat == 0:
        return 5
    return -(-5 * sat // (sat + unsat))  # ceiling


def grades_verdict(grades: dict) -> str:
    """FakeHealth's rule applied to the model's ratings: fewer than 3 stars = MISLEADING."""
    return "MISLEADING" if grades_stars(grades) < 3 else "TRUE"


def criteria_guidance(notes: dict[int, list[str]] | None = None) -> str:
    """The criteria block of prompts 2 and 3; ``notes``: criterion number -> bullets."""
    head = ("Health news experts judge a story against ten criteria. Criteria 5 and 10 are met when the "
            "story does not do what they ask about.")
    if notes:
        head += " For some criteria, notes summarize problems the experts found in stories that failed them."
    lines = [head]
    for i, question in enumerate(STORY_CRITERIA, 1):
        lines.append(f"{i}. {question}")
        lines += [f"   - {b}" for b in (notes or {}).get(i, [])]
    return "\n".join(lines)


_feedback_notes: dict[int, list[str]] | None = None


def feedback_notes() -> dict[int, list[str]]:
    """Criterion number -> bullets of prompt 3 (fails loudly if not written yet)."""
    global _feedback_notes
    if _feedback_notes is None:
        data = json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
        _feedback_notes = {int(k): v["bullets"] for k, v in data["criteria"].items()}
    return _feedback_notes

# Qwen's documented way to cut thinking short when a budget runs out.
EARLY_STOP_TEXT = (
    "\n\nConsidering the limited time by the user, I have to give the solution "
    "based on the thinking directly now.\n</think>\n\n"
)

THINK_START_ID = 248068  # <think>
THINK_END_ID = 248069  # </think>
IM_END_ID = 248046  # <|im_end|>
ENDOFTEXT_ID = 248044  # <|endoftext|>
DOUBLE_NEWLINE_ID = 271  # "\n\n"

# Sampling follows the Qwen3.6 model card recommendations for each mode.
SAMPLING_THINK = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)
SAMPLING_NOTHINK = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)

# Reasoning conditions. `budget` is the max number of thinking tokens; None = no
# thinking. Budgets set by the team on 3 Nov 2026 (short / medium / long reasoning).
# Runs before that used low 256 and medium 512, a quarter and a half of the natural
# thinking length in a pilot (results/pilot_thinking_lengths.json).
CONDITIONS: dict[str, dict] = {
    "off": {"thinking": False, "budget": None},
    "low": {"thinking": True, "budget": 1024},
    "medium": {"thinking": True, "budget": 4096},
    "high": {"thinking": True, "budget": 16384},
}


def user_message(claim: str, evidence: str | None = None, kind: str | None = None) -> str:
    """Closed-book prompt; with ``evidence`` (a claim row's "evidence" field) the
    evidence-conditioned prompt: a table, or a news story when ``kind`` (the row's
    "evidence_kind") is "news", with the experts' criteria ("news_criteria") or with the
    criteria and the summaries of the experts' notes ("news_feedback"); the "news_graded" /
    "news_graded_feedback" kinds ask for a rating per criterion (GRADED_KINDS)."""
    if evidence is None:
        return PROMPT_TEMPLATE.format(claim=claim.strip())
    if kind in ("news_criteria", "news_feedback") or kind in GRADED_KINDS:
        guidance = criteria_guidance(feedback_notes() if kind.endswith("feedback") else None)
        template = NEWS_GRADED_TEMPLATE if kind in GRADED_KINDS else NEWS_GUIDED_TEMPLATE
        return template.format(claim=claim.strip(), evidence=evidence.strip(), guidance=guidance)
    template = NEWS_PROMPT_TEMPLATE if kind == "news" else EVIDENCE_PROMPT_TEMPLATE
    return template.format(claim=claim.strip(), evidence=evidence.strip())


def prompt_ids(tokenizer, claim: str, thinking: bool, evidence: str | None = None, kind: str | None = None) -> list[int]:
    """Chat-formatted prompt token ids, ending with the assistant header
    (``<think>\\n`` when thinking, ``<think>\\n\\n</think>\\n\\n`` when not)."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(claim, evidence, kind)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    return tokenizer.encode(text, add_special_tokens=False)


_VERDICT_RE = re.compile(r"\b(TRUE|MISLEADING)\b", re.IGNORECASE)


def parse_verdict(answer: str) -> str | None:
    """First TRUE/MISLEADING word in the final answer (case-insensitive)."""
    if answer is None:
        return None
    m = _VERDICT_RE.search(answer)
    return m.group(1).upper() if m else None


_FALSE_RE = re.compile(r"\bFALSE\b")  # upper case only: a label, not prose like "a false positive"


def resolve_verdict(r: dict) -> tuple[str | None, str]:
    """Final verdict used by every analysis, and where it came from.

    parsed    the answer contains TRUE / MISLEADING (``parse_verdict``)
    synonym   the answer uses the label FALSE, which the prompt defines as MISLEADING
    fallback  no label in the answer (budget-cut thinking that keeps reasoning past
              ``</think>``): the more likely of the two label tokens at the first
              answer position, i.e. ``p_misleading >= 0.5``
    none      none of the above (no label token in the top-20 logprobs)
    """
    if r.get("verdict") in ("TRUE", "MISLEADING"):
        return r["verdict"], "parsed"
    if _FALSE_RE.search(r.get("answer_text") or ""):
        return "MISLEADING", "synonym"
    p = r.get("p_misleading")
    if p is not None and p == p:
        return ("MISLEADING" if p >= 0.5 else "TRUE"), "fallback"
    return None, "none"


def with_final_verdict(rows: list[dict]) -> list[dict]:
    """Keep the raw parse in ``verdict_raw`` and put ``resolve_verdict`` in ``verdict``."""
    for r in rows:
        if "verdict_source" not in r:
            r["verdict_raw"] = r.get("verdict")
            r["verdict"], r["verdict_source"] = resolve_verdict(r)
    return rows


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
