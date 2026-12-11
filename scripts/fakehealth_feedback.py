"""Expert-note summaries for FakeHealth prompt 3 (Singla et al. 2025, adapted).

For four review criteria, the experts' notes on stories that failed the criterion are
summarized into short bullet points, which common.criteria_guidance adds to the prompt.
As in the paper, 50 failed stories per criterion and the same model writes the summary
(thinking off, greedy; structured output: a JSON list of bullets). Unlike the paper, the
notes come from three-star HealthStory stories, which are not in the evaluated set
(0-2 and 4-5 stars), so no evaluated story's review reaches the prompt. The paper's fifth
summarized criterion (sensational language) is a news-release criterion that HealthStory
does not have.

Usage: python fakehealth_feedback.py [--base-url http://127.0.0.1:8000]
Writes common.FEEDBACK_FILE (data/interim/fakehealth_feedback_summaries.json).
"""

from __future__ import annotations

import argparse
import json
import random

import httpx

from common import DATA_DIR, FEEDBACK_FILE, STORY_CRITERIA

CRITERIA = (2, 4, 5, 9)  # benefits, quality of evidence, disease-mongering, novelty
N_NOTES = 50
SCHEMA = {
    "type": "object",
    "properties": {"bullets": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 8}},
    "required": ["bullets"],
    "additionalProperties": False,
}
INSTRUCTION = (
    "Below are notes that health news experts wrote when a news story did not meet this review "
    "criterion:\n\"{question}\"\n\n"
    "Summarize the recurring problems the experts describe as short bullet points that a reviewer "
    "could use to check another story against this criterion. Do not mention specific stories, "
    "products, organizations or people.\n\nNotes:\n{notes}"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3.6-27b")
    args = ap.parse_args()

    reviews = json.loads((DATA_DIR / "raw" / "fakehealth" / "repo" / "dataset" / "reviews" / "HealthStory.json")
                         .read_text(encoding="utf-8"))
    three = sorted((r for r in reviews if r["rating"] == 3), key=lambda r: r["news_id"])
    rng = random.Random(0)
    out = {"source": "HealthStory three-star stories (not in the evaluated set)", "model": args.model,
           "n_notes": N_NOTES, "criteria": {}}
    for i in CRITERIA:
        question = STORY_CRITERIA[i - 1]
        failed = [r for r in three
                  if r["criteria"][i - 1]["question"].strip() == question
                  and r["criteria"][i - 1]["answer"] == "Not Satisfactory"
                  and (r["criteria"][i - 1].get("explanation") or "").strip()]
        picked = rng.sample(failed, N_NOTES)
        notes = "\n\n".join(f"{k}. {' '.join(r['criteria'][i - 1]['explanation'].split())}" for k, r in enumerate(picked, 1))
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": INSTRUCTION.format(question=question, notes=notes)}],
            "temperature": 0.0,
            "seed": 0,
            "max_tokens": 4096,
            "chat_template_kwargs": {"enable_thinking": False},
            "structured_outputs": {"json": SCHEMA},
        }
        resp = httpx.post(f"{args.base_url}/v1/chat/completions", json=body, timeout=900.0)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        bullets = [" ".join(b.split()) for b in json.loads(choice["message"]["content"])["bullets"]]
        out["criteria"][str(i)] = {"question": question, "failed_three_star": len(failed),
                                   "story_ids": [r["news_id"] for r in picked],
                                   "finish_reason": choice["finish_reason"], "bullets": bullets}
        print(f"criterion {i} ({len(failed)} failed three-star stories): {len(bullets)} bullets", flush=True)
        for b in bullets:
            print("   -", b, flush=True)
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    FEEDBACK_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", FEEDBACK_FILE)


if __name__ == "__main__":
    main()
