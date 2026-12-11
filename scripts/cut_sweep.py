"""What would the model answer if its thinking were stopped earlier?

Takes the stored high-reasoning traces (none of them cut by the budget) and stops each one
after 0%, 10%, ..., 90% of its thinking tokens, and at token 1,024 (the low budget). At each
stop it appends Qwen's early-stop text and asks for the structured answer, exactly as a
budget cut does. The 100% point is the stored answer. Prompt and thinking are the same at
every point of a story; only the stopping point changes.

The points of one story are requested in order, so each request extends the previous
prefix (the server's prefix cache then only reads the new tokens).

Usage: python cut_sweep.py [--datasets fakehealth,fakehealth_p2,fakehealth_p3] [--limit N]
Writes results/generations/<dataset>/cut_sweep.jsonl (one row per story and stopping point).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

from transformers import AutoTokenizer

from common import CONDITIONS, MODEL_DIR, RESULTS_DIR, SAMPLING_THINK, THINK_END_ID, read_jsonl
from generate import ANSWER_CHOICES, ANSWER_MAX_TOKENS, TOP_LOGPROBS, Runner, first_token_label_probs, seed_for

FRACTIONS = [i / 10 for i in range(10)]
LOW_BUDGET = CONDITIONS["low"]["budget"]


def stops(n: int) -> list[tuple[str, int]]:
    """(label, number of thinking tokens kept) for a trace of n thinking tokens, in increasing order."""
    pts = [(f"{f:.1f}", round(f * n)) for f in FRACTIONS]
    if n > LOW_BUDGET:
        pts.append((str(LOW_BUDGET), LOW_BUDGET))
    return sorted(pts, key=lambda p: p[1])


async def run_story(runner: Runner, rec: dict, done: set, out) -> int:
    think = rec["think_ids"][:-1]  # without the closing </think>
    n_new = 0
    async with runner.sem:
        for label, k in stops(len(think)):
            if (rec["uid"], label) in done:
                continue
            r = await runner.complete(
                rec["prompt_ids"] + think[:k] + runner.early_stop_ids,
                max_tokens=ANSWER_MAX_TOKENS,
                logprobs=TOP_LOGPROBS,
                seed=seed_for(rec["uid"], f"high@{label}", 2),
                structured_outputs={"choice": ANSWER_CHOICES},
                **SAMPLING_THINK,
            )
            c = r["choices"][0]
            _, text = runner.decode_answer(c)
            if text not in ANSWER_CHOICES:
                raise RuntimeError(f"answer of {rec['uid']} at {label} is not one label: {text!r}")
            row = {"uid": rec["uid"], "dataset": rec["dataset"], "gold": rec["gold"], "point": label, "k": k,
                   "n_think": len(think), "answer_text": text, "verdict": text,
                   "answer_finish": c.get("finish_reason"), "full_verdict": rec["verdict"],
                   **{a: b for a, b in first_token_label_probs(c, runner.tok).items() if a != "first_top"}}
            out.write(json.dumps(row) + "\n")
            out.flush()
            n_new += 1
    return n_new


async def main_async(args) -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    runner = Runner(args.base_url, args.model, tok, args.concurrency)
    n_failed = 0
    for ds in args.datasets.split(","):
        recs = {}
        for r in read_jsonl(RESULTS_DIR / "generations" / ds / "high.jsonl"):
            if r["think_ids"] and r["think_ids"][-1] == THINK_END_ID:  # ended on its own
                recs.setdefault(r["uid"], r)
        recs = list(recs.values())
        if args.limit:
            recs = random.Random(0).sample(recs, min(args.limit, len(recs)))
        path = (Path(args.out_dir) if args.out_dir else RESULTS_DIR / "generations") / ds / "cut_sweep.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["uid"], r["point"]) for r in read_jsonl(path)} if path.exists() else set()
        print(f"{ds}: {len(recs)} uncut high traces, {len(done)} points already done", flush=True)
        t0, n_done, n_rows = time.time(), 0, 0
        with open(path, "a", encoding="utf-8") as out:
            tasks = [asyncio.create_task(run_story(runner, r, done, out)) for r in recs]
            for fut in asyncio.as_completed(tasks):
                try:
                    n_rows += await fut
                except Exception as e:  # keep going; missing points are filled on rerun
                    n_failed += 1
                    print("story failed:", repr(e)[:300], flush=True)
                n_done += 1
                if n_done % args.log_every == 0 or n_done == len(recs):
                    print(f"[{ds} {n_done}/{len(recs)}] {(time.time() - t0) / 60:.1f} min, {n_rows} new points", flush=True)
    await runner.client.aclose()
    if n_failed:
        raise SystemExit(f"{n_failed} stories failed; run again to fill the missing points")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="fakehealth,fakehealth_p2,fakehealth_p3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen3.6-27b")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--log-every", type=int, default=100)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
