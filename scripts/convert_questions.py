"""Convert yes/no research questions (PubMedQA-L, BioASQ yes/no) into declarative
claims, so they can go through the same TRUE / MISLEADING prompt as SciFact.

Method (fixed, so the conversion is consistent and documented):
  - each question is rewritten by Qwen3.6-27B itself (served by vLLM), thinking
    off, greedy decoding, with the fixed instruction and examples below; the
    examples are written for this script and are not taken from any dataset;
  - the claim asserts the "yes" answer, so gold YES -> TRUE, NO -> MISLEADING
    (MAYBE is kept in the file but excluded from P/R, like NEI);
  - automatic checks flag rewrites that drop content words or modal verbs,
    misspell a word of the question, add negation or hedges, or are not a single
    declarative sentence. Flagged rows are listed for manual review;
    data/interim/<dataset>_claim_fixes.json holds any manual corrections
    (uid -> claim), applied by prepare_data.py.

Usage:
  python convert_questions.py --dataset pubmedqa [--limit 10]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re

import httpx

from common import DATA_DIR, read_jsonl, write_jsonl

RAW = DATA_DIR / "raw"
INTERIM = DATA_DIR / "interim"

INSTRUCTION = (
    "Rewrite the yes/no research question below as one declarative sentence that "
    "states the \"yes\" answer.\n"
    "Rules:\n"
    "- Keep every specific detail: population, intervention or exposure, comparison, "
    "outcome, setting.\n"
    "- Do not answer the question or judge it. Do not add or remove negation. Do not "
    "add hedges (may, might, possibly) unless the question has them.\n"
    "- Keep any modal verb of the question (can, could, should, would, will, may, might): "
    "\"Can X reduce Y?\" becomes \"X can reduce Y.\", not \"X reduces Y.\"\n"
    "- If the question starts with a title-style phrase (\"X: does it ...?\"), work "
    "that phrase into the sentence.\n"
    "- Replace \"we\" with an impersonal wording.\n"
    "- Output only the sentence."
)

EXAMPLES = [
    ("Does vitamin D supplementation reduce the risk of fractures in older adults?",
     "Vitamin D supplementation reduces the risk of fractures in older adults."),
    ("Is obesity associated with worse outcomes after total knee replacement?",
     "Obesity is associated with worse outcomes after total knee replacement."),
    ("Statin therapy after ischaemic stroke: does it improve long-term survival?",
     "Statin therapy after ischaemic stroke improves long-term survival."),
    ("Can bedside ultrasound accurately detect appendicitis in children?",
     "Bedside ultrasound can accurately detect appendicitis in children."),
    ("Could a low-carbohydrate diet lower HbA1c in adults with type 2 diabetes?",
     "A low-carbohydrate diet could lower HbA1c in adults with type 2 diabetes."),
    ("Hospital mortality in 2005 and 2015: are emergency admissions becoming riskier?",
     "Emergency admissions became riskier between 2005 and 2015, as measured by hospital mortality."),
    ("Should all patients with atrial fibrillation receive anticoagulation?",
     "All patients with atrial fibrillation should receive anticoagulation."),
    ("Are there sex differences in the presentation of acute myocardial infarction?",
     "There are sex differences in the presentation of acute myocardial infarction."),
    ("Telemedicine follow-up in rural clinics: a cost-effective alternative?",
     "Telemedicine follow-up in rural clinics is a cost-effective alternative."),
    ("Do we still need routine chest radiographs after central line placement?",
     "Routine chest radiographs are still needed after central line placement."),
    ("Is it safe to discharge patients on the day of laparoscopic cholecystectomy?",
     "It is safe to discharge patients on the day of laparoscopic cholecystectomy."),
    ("Does the timing of surgery affect mortality in elderly hip fracture patients?",
     "The timing of surgery affects mortality in elderly hip fracture patients."),
]

STOP = set(
    "a an the of in on at to for from by with and or as is are was were be been being "
    "do does did can could should would will shall may might must has have had there "
    "it its this that these those we our us you your they their than then into over "
    "under between among during after before within without about which who whom what "
    "when where why how whether".split()
)
MODAL = re.compile(r"\b(can|could|should|would|will|may|might|must)\b", re.I)
NEGATION = re.compile(r"\b(not|no|never|none|neither|nor|cannot)\b|n't\b", re.I)
HEDGE = re.compile(r"\b(may|might|possibly|perhaps|likely|potentially)\b", re.I)


def load_questions(dataset: str) -> list[dict]:
    if dataset == "pubmedqa":
        d = json.loads((RAW / "pubmedqa" / "ori_pqal.json").read_text())
        return [
            {"uid": f"pubmedqa-{pmid}", "orig_id": pmid, "question": v["QUESTION"].strip(),
             "answer": v["final_decision"]}
            for pmid, v in d.items()
        ]
    if dataset == "bioasq":
        out = []
        for path in sorted((RAW / "bioasq").glob("*.json")):
            for q in json.loads(path.read_text())["questions"]:
                if q.get("type") != "yesno":
                    continue
                ans = q["exact_answer"]
                ans = (ans[0] if isinstance(ans, list) else ans).strip().lower()
                out.append({"uid": f"bioasq-{q['id']}", "orig_id": q["id"],
                            "question": q["body"].strip(), "answer": ans})
        return out
    raise ValueError(dataset)


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def content_recall(question: str, claim: str) -> float:
    """Share of the question's content words found in the claim (5-character
    prefix match, so "reduce" ~ "reduces", "contributing" ~ "contribute")."""
    q = words(question)
    if not q:
        return 1.0
    c = {w[:5] for w in words(claim)}
    return sum(w[:5] in c for w in q) / len(q)


def _stem(w: str) -> str:
    for suf in ("ies", "ing", "es", "ed", "s", "d", "ly", "y", "e"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _edits(a: str, b: str) -> int:
    """Edit distance with transpositions (optimal string alignment)."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def near_misses(question: str, claim: str) -> list[str]:
    """Claim words not in the question but within two edits of a question word, other than
    inflections: usually a typo made by the rewrite ("endoscopy" -> "endosscopy")."""
    qw = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]*", question)}
    qs = {_stem(w) for w in qw}
    out = []
    for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]*", claim):
        wl = w.lower()
        if len(wl) < 5 or wl in qw or _stem(wl) in qs:
            continue
        if any(len(x) >= 5 and _edits(wl, x) <= 2 and not (x.startswith(wl) or wl.startswith(x)) for x in qw):
            out.append(w)
    return out


def checks(question: str, claim: str) -> dict:
    flags = []
    if near_misses(question, claim):
        flags.append("word_changed")
    if "?" in claim or not claim.endswith("."):
        flags.append("not_declarative")
    if len(re.findall(r"(?<!\b[A-Z])[.!?](\s|$)", claim)) > 1:
        flags.append("multiple_sentences")
    if len(NEGATION.findall(claim)) > len(NEGATION.findall(question)):
        flags.append("negation_added")
    if len(NEGATION.findall(claim)) < len(NEGATION.findall(question)):
        flags.append("negation_removed")
    if len(HEDGE.findall(claim)) > len(HEDGE.findall(question)):
        flags.append("hedge_added")
    if {m.lower() for m in MODAL.findall(question)} - {m.lower() for m in MODAL.findall(claim)}:
        flags.append("modal_dropped")
    rec = content_recall(question, claim)
    if rec < 0.8:
        flags.append("content_dropped")
    return {"content_recall": round(rec, 3), "flags": flags}


JUDGE = (
    "Below is a yes/no research question and a sentence meant to state its \"yes\" answer.\n\n"
    "Question: {question}\nSentence: {claim}\n\n"
    "Does the sentence mean exactly what a \"yes\" answer to the question would mean: the same "
    "subject, relationship, strength (for example \"can\" versus \"does\") and conditions, with "
    "nothing added or dropped that changes the meaning? Leaving out a title-style description of "
    "the study (for example \"Proof of concept study:\") is fine.\n"
    "Answer with one word: SAME or DIFFERENT."
)


def messages(question: str) -> list[dict]:
    shots = "\n\n".join(f"Question: {q}\nSentence: {s}" for q, s in EXAMPLES)
    return [{"role": "user",
             "content": f"{INSTRUCTION}\n\nExamples:\n\n{shots}\n\nQuestion: {question}\nSentence:"}]


async def chat_all(bodies: list[dict], base_url: str, concurrency: int) -> list[dict]:
    """POST each body to /v1/chat/completions (with retries); returns the first choices."""
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:

        async def one(body: dict) -> dict:
            async with sem:
                for attempt in range(5):
                    try:
                        resp = await client.post(f"{base_url}/v1/chat/completions", json=body)
                        resp.raise_for_status()
                        return resp.json()["choices"][0]
                    except (httpx.HTTPError, KeyError, json.JSONDecodeError):
                        if attempt == 4:
                            raise
                        await asyncio.sleep(10 * (attempt + 1))

        return await asyncio.gather(*(one(b) for b in bodies))


def base_body(model: str, msgs: list[dict], max_tokens: int) -> dict:
    return {"model": model, "messages": msgs, "temperature": 0.0, "max_tokens": max_tokens,
            "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}


def convert(rows: list[dict], base_url: str, model: str, concurrency: int) -> list[dict]:
    bodies = [base_body(model, messages(r["question"]), 160) for r in rows]
    out = []
    for r, ch in zip(rows, asyncio.run(chat_all(bodies, base_url, concurrency))):
        claim = " ".join(ch["message"]["content"].strip().strip('"').split())
        out.append({**r, "claim": claim, **checks(r["question"], claim)})
    return out


def verify(rows: list[dict], base_url: str, model: str, concurrency: int) -> list[dict]:
    """Same-model check: does the claim mean exactly the "yes" answer? The answer is
    constrained to SAME or DIFFERENT (structured output; PubMedQA-L was judged before
    this was added, with the same decision rule on the first answer token)."""
    bodies = []
    for r in rows:
        b = base_body(model, [{"role": "user", "content": JUDGE.format(question=r["question"], claim=r["claim"])}], 8)
        bodies.append({**b, "logprobs": True, "top_logprobs": 10,
                       "structured_outputs": {"choice": ["SAME", "DIFFERENT"]}})
    out = []
    for r, ch in zip(rows, asyncio.run(chat_all(bodies, base_url, concurrency))):
        tops = ch["logprobs"]["content"][0]["top_logprobs"]
        p_same = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().upper().startswith("S"))
        p_diff = sum(math.exp(t["logprob"]) for t in tops if t["token"].strip().upper().startswith("D"))
        p_diff = p_diff / (p_same + p_diff) if p_same + p_diff > 0 else float("nan")
        flags = [f for f in r["flags"] if f != "judge_different"] + (["judge_different"] if p_diff >= 0.5 else [])
        out.append({**r, "judge": ch["message"]["content"].strip(), "p_different": round(p_diff, 4), "flags": flags})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["pubmedqa", "bioasq"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--concurrency", type=int, default=4)  # runs next to other jobs
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true", help="judge an existing claims file")
    args = ap.parse_args()

    path = INTERIM / (f"{args.dataset}_claims.jsonl" if not args.limit else f"{args.dataset}_claims_test.jsonl")
    if args.verify:
        out = verify(read_jsonl(path), args.base_url, args.model, args.concurrency)
    else:
        rows = load_questions(args.dataset)
        if args.limit:
            rows = rows[: args.limit]
        out = convert(rows, args.base_url, args.model, args.concurrency)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, out)
    flagged = [r for r in out if r["flags"]]
    print(f"{len(out)} rows, {len(flagged)} flagged -> {path}")
    for r in flagged:
        print(f"  {r['uid']} {r['flags']} {r['content_recall']} {r.get('p_different', '')}\n    Q: {r['question']}\n    S: {r['claim']}")


if __name__ == "__main__":
    main()
