"""Run the items through Qwen3.6-27B (served by vLLM) at each reasoning level and store
full transcripts (token ids included), so the J-lens analysis can replay exactly the same
sequences.

Reasoning levels are thinking budgets (budget forcing on the thinking block):
  stage 1: generate the thinking (stop at </think>, max_tokens = budget)
           - finished on its own -> append "\\n\\n"
           - budget exhausted    -> append Qwen's early-stop text (closes </think>)
  stage 2: generate the answer from prompt + thinking (+ suffix).
"off" uses enable_thinking=False (an empty think block) and only stage 2.

The answer is always a structured output (vLLM structured outputs; the server runs the
qwen3 reasoning parser, so the constraint starts after </think>, which every stage-2
prompt already contains):
  - one of the two labels, with the top-20 logprobs of its first token (p_misleading);
  - for rows of a graded kind (common.GRADED_KINDS), one JSON object (common.GRADE_SCHEMA)
    with a rating per criterion and the overall verdict. Their "verdict" is counted from
    the ratings (common.grades_verdict); the model's own overall verdict is kept in "overall".

Finished items are skipped, so an interrupted run can simply be started again.

Usage:
  python generate.py --dataset fakehealth --conditions off,low,medium,high
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer

from common import (
    CONDITIONS,
    DATA_DIR,
    DOUBLE_NEWLINE_ID,
    EARLY_STOP_TEXT,
    ENDOFTEXT_ID,
    GRADE_KEYS,
    GRADE_SCHEMA,
    GRADED_KINDS,
    IM_END_ID,
    LABELS,
    MODEL_DIR,
    RESULTS_DIR,
    SAMPLING_NOTHINK,
    SAMPLING_THINK,
    THINK_END_ID,
    grades_stars,
    grades_verdict,
    prompt_ids,
    read_jsonl,
)

ANSWER_CHOICES = list(LABELS)
ANSWER_MAX_TOKENS = 24  # a label takes a few tokens; the constraint ends the answer after it
GRADE_MAX_TOKENS = 400  # the JSON object takes about 150 tokens; a cut answer is retried, never kept
TOP_LOGPROBS = 20


def seed_for(uid: str, condition: str, stage: int) -> int:
    h = hashlib.sha256(f"{uid}|{condition}|{stage}".encode()).hexdigest()
    return int(h[:8], 16)


def parse_token_ids(choice: dict) -> list[int]:
    """Generated token ids from a vLLM completion choice."""
    if choice.get("token_ids") is not None:
        return list(choice["token_ids"])
    lp = choice.get("logprobs") or {}
    toks = lp.get("tokens") or []
    if toks and all(isinstance(t, str) and t.startswith("token_id:") for t in toks):
        return [int(t.split(":", 1)[1]) for t in toks]
    raise RuntimeError("server did not return token ids")


def first_token_label_probs(choice: dict, tokenizer) -> dict:
    """Probability mass on TRUE-like vs MISLEADING-like first answer tokens.

    Uses the top-20 logprobs of the first answer token. A token counts as
    TRUE-like if it decodes (stripped, case-insensitive) to a prefix of "true",
    MISLEADING-like if it is a prefix of "misleading" ("M", "MIS", "Mis", ...).
    """
    lp = choice.get("logprobs") or {}
    tops = lp.get("top_logprobs") or []
    if not tops:
        return {}
    first = tops[0] or {}
    p_true = p_mis = 0.0
    decoded = {}
    for key, logprob in first.items():
        tid = int(key.split(":", 1)[1]) if key.startswith("token_id:") else None
        text = tokenizer.decode([tid]) if tid is not None else key
        decoded[text] = logprob
        s = text.strip().lower().lstrip("*\"'")
        if not s:
            continue
        if "true".startswith(s):
            p_true += math.exp(logprob)
        elif "misleading".startswith(s):
            p_mis += math.exp(logprob)
    out = {"p_true_tok": p_true, "p_mis_tok": p_mis}
    if p_true + p_mis > 0:
        out["p_misleading"] = p_mis / (p_true + p_mis)
    out["first_top"] = dict(sorted(decoded.items(), key=lambda kv: -kv[1])[:8])
    return out


class Runner:
    def __init__(self, base_url: str, model: str, tokenizer, concurrency: int):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tok = tokenizer
        self.sem = asyncio.Semaphore(concurrency)
        # httpx defaults to 100 pooled connections, which silently caps concurrency.
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(3600.0),
            limits=httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 16),
        )
        self.early_stop_ids = tokenizer.encode(EARLY_STOP_TEXT, add_special_tokens=False)
        self.close_ids = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)

    async def complete(self, prompt: list[int], **kw) -> dict:
        body = {
            "model": self.model,
            "prompt": prompt,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "skip_special_tokens": False,
            **kw,
        }
        for attempt in range(5):
            try:
                r = await self.client.post(f"{self.base_url}/v1/completions", json=body)
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, json.JSONDecodeError):
                if attempt == 4:
                    raise
                await asyncio.sleep(5 * (attempt + 1) + random.random())

    def decode_answer(self, choice: dict) -> tuple[list[int], str]:
        ids = parse_token_ids(choice)
        return ids, self.tok.decode([t for t in ids if t not in (IM_END_ID, ENDOFTEXT_ID)])

    async def run_one(self, claim: dict, condition: str) -> dict:
        cfg = CONDITIONS[condition]
        uid = claim["uid"]
        t0 = time.time()
        async with self.sem:
            p_ids = prompt_ids(self.tok, claim["claim"], cfg["thinking"], claim.get("evidence"), claim.get("evidence_kind"))
            rec = {
                "uid": uid,
                "dataset": claim["dataset"],
                "condition": condition,
                "budget": cfg["budget"],
                "gold": claim["gold"],
                "claim": claim["claim"],
                "prompt_ids": p_ids,
            }
            think_ids: list[int] = []
            suffix_ids: list[int] = []
            if cfg["thinking"]:
                r1 = await self.complete(
                    p_ids,
                    max_tokens=cfg["budget"],
                    stop_token_ids=[THINK_END_ID],
                    include_stop_str_in_output=True,
                    seed=seed_for(uid, condition, 1),
                    **SAMPLING_THINK,
                )
                c1 = r1["choices"][0]
                think_ids = parse_token_ids(c1)
                finish = c1.get("finish_reason")
                if think_ids and think_ids[-1] == THINK_END_ID:
                    end = "natural"
                    suffix_ids = [DOUBLE_NEWLINE_ID]
                elif finish == "length":
                    end = "budget"
                    suffix_ids = self.early_stop_ids
                else:  # model ended its turn without closing </think> (rare)
                    end = f"other:{finish}"
                    think_ids = [t for t in think_ids if t not in (IM_END_ID, ENDOFTEXT_ID)]
                    suffix_ids = self.close_ids
                rec.update(
                    think_end=end,
                    n_think_tokens=len(think_ids),
                    think_text=self.tok.decode(think_ids),
                )
            rec.update(think_ids=think_ids, suffix_ids=suffix_ids)
            answer = self.answer_grades if claim.get("evidence_kind") in GRADED_KINDS else self.answer
            rec.update(await answer(p_ids + think_ids + suffix_ids, uid, condition))
            rec["seconds"] = round(time.time() - t0, 2)
            return rec

    async def answer(self, prefix: list[int], uid: str, condition: str) -> dict:
        """Stage 2: one of the two labels, after the closed think block."""
        sampling = SAMPLING_THINK if CONDITIONS[condition]["thinking"] else SAMPLING_NOTHINK
        r2 = await self.complete(
            prefix,
            max_tokens=ANSWER_MAX_TOKENS,
            logprobs=TOP_LOGPROBS,
            seed=seed_for(uid, condition, 2),
            structured_outputs={"choice": ANSWER_CHOICES},
            **sampling,
        )
        c2 = r2["choices"][0]
        ans_ids, ans_text = self.decode_answer(c2)
        if ans_text not in ANSWER_CHOICES or c2.get("finish_reason") != "stop":
            raise RuntimeError(f"answer of {uid} ({condition}) is not one label: {ans_text!r}")
        return {
            "answer_ids": ans_ids,
            "answer_text": ans_text,
            "verdict": ans_text,
            "answer_mode": "choice",
            "answer_finish": c2.get("finish_reason"),
            **first_token_label_probs(c2, self.tok),
        }

    async def answer_grades(self, prefix: list[int], uid: str, condition: str) -> dict:
        """Stage 2 for the graded prompts: one JSON object with a rating per criterion and the
        overall verdict. Sampled like the other answers, but without the presence penalty of the
        no-thinking mode, which would penalize giving the same rating twice."""
        sampling = {**(SAMPLING_THINK if CONDITIONS[condition]["thinking"] else SAMPLING_NOTHINK), "presence_penalty": 0.0}
        for attempt in range(3):
            r2 = await self.complete(
                prefix,
                max_tokens=GRADE_MAX_TOKENS,
                seed=seed_for(uid, condition, 2) + attempt,
                structured_outputs={"json": GRADE_SCHEMA},
                **sampling,
            )
            c2 = r2["choices"][0]
            ans_ids, ans_text = self.decode_answer(c2)
            try:
                grades = json.loads(ans_text)
            except json.JSONDecodeError:
                continue
            if c2.get("finish_reason") == "stop" and list(grades) == GRADE_KEYS + ["overall"]:
                return {
                    "answer_ids": ans_ids,
                    "answer_text": ans_text,
                    "grades": {k: grades[k] for k in GRADE_KEYS},
                    "overall": grades["overall"],
                    "stars": grades_stars(grades),
                    "verdict": grades_verdict(grades),
                    "answer_mode": "json",
                    "answer_finish": c2.get("finish_reason"),
                    "answer_attempts": attempt + 1,
                }
        raise RuntimeError(f"no complete JSON answer for {uid} ({condition})")


async def main_async(args) -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    claims = read_jsonl(DATA_DIR / "processed" / f"{args.dataset}_binary.jsonl")
    if args.limit:
        claims = random.Random(args.sample_seed).sample(claims, min(args.limit, len(claims)))
    for name, budget in (args.budget or {}).items():
        CONDITIONS[name]["budget"] = budget
    out_dir = Path(args.out_dir) if args.out_dir else RESULTS_DIR / "generations" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = Runner(args.base_url, args.model, tok, args.concurrency)
    conditions = args.conditions.split(",")
    files, done = {}, {}
    for c in conditions:
        path = out_dir / f"{c}.jsonl"
        done[c] = {r["uid"] for r in read_jsonl(path)} if path.exists() else set()
        files[c] = open(path, "a", encoding="utf-8")

    # Longest jobs first keeps the batch full at the end of the run.
    order = sorted(conditions, key=lambda c: -(CONDITIONS[c]["budget"] or 0))
    jobs = [(cl, c) for c in order for cl in claims if cl["uid"] not in done[c]]
    print(f"{len(jobs)} jobs ({len(claims)} items x {conditions}), finished ones skipped", flush=True)

    t0 = time.time()
    n_done, n_failed, n_tokens = 0, 0, 0
    tasks = [asyncio.create_task(runner.run_one(cl, c)) for cl, c in jobs]
    for fut in asyncio.as_completed(tasks):
        try:
            rec = await fut
        except Exception as e:  # keep going; failed jobs are retried on rerun
            n_failed += 1
            print("job failed:", repr(e)[:300], flush=True)
            continue
        files[rec["condition"]].write(json.dumps(rec, ensure_ascii=False) + "\n")
        files[rec["condition"]].flush()
        n_done += 1
        n_tokens += len(rec["answer_ids"]) + rec.get("n_think_tokens", 0)
        if n_done % args.log_every == 0 or n_done == len(jobs):
            el = time.time() - t0
            print(f"[{n_done}/{len(jobs)}] {el/60:.1f} min, {n_tokens/el:.0f} gen tok/s", flush=True)
    for f in files.values():
        f.close()
    await runner.client.aclose()
    if n_failed:
        raise SystemExit(f"{n_failed} of {len(jobs)} jobs failed; run again to retry them")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--conditions", default="off,low,medium,high")
    ap.add_argument("--limit", type=int, default=0, help="random sample of this many items (testing)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument(
        "--budget",
        type=lambda s: {k: int(v) for k, v in (kv.split("=") for kv in s.split(","))},
        default=None,
        help="override thinking budgets, e.g. low=256,medium=1024",
    )
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
