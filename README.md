# Does reasoning help Qwen3.6-27B spot misleading health information?

Experiments on how a reasoning model judges health news, and what its internal state shows while it does.
Three questions, set by the team:

1. Run health claims through Qwen at four reasoning levels (off, low, medium, high) and compare classification performance.
2. Use the J-space readout (Jacobian lens) to see whether the verdict is already present before the model reasons, or emerges during reasoning.
3. Break the errors into false positives and false negatives to see where the model is miscalibrated.

Reports: [`docs/fakehealth_pilot_report.pdf`](docs/fakehealth_pilot_report.pdf) (figures and tables, 6 Nov 2026) and
[`docs/low_vs_high_examples.pdf`](docs/low_vs_high_examples.pdf) (stories that low reasoning gets right and high gets wrong).
Every design choice and its reason: [`docs/design_decisions.md`](docs/design_decisions.md).

## Set-up in brief

- **Model**: Qwen3.6-27B, full BF16 weights, served with vLLM. Every answer is a structured output (one of TRUE / MISLEADING, or a JSON object of ratings).
- **Reasoning levels**: Qwen3.6 only switches thinking on or off, so the levels are thinking budgets: off, low = 1,024, medium = 4,096, high = 16,384 thinking tokens. When a budget runs out, Qwen's early-stop text closes the thinking and the model answers.
- **Data**: FakeHealth HealthStory, 1,108 news stories rated by HealthNewsReview.org reviewers on ten reporting criteria (0-2 stars = MISLEADING, 457; 4-5 stars = TRUE, 651; 3-star stories left out).
- **Prompts**, following Singla et al. (2025): 1 zero-shot; 2 with the reviewers' ten criteria; 3 with the criteria and short summaries of reviewer notes. A graded variant of 2 and 3 asks for a rating per criterion.
- **J-space**: the J-lens verdict score V (lens logits of MISLEADING-type words minus TRUE-type words, layers 24-59) is read before any reasoning token for every story, and along the whole transcript for every wrong output.

One sample per story and level. Positive class = MISLEADING.

## Results (FakeHealth, 1,108 stories)

One-word answers, macro-F1 (accuracy):

| prompt | off | low | medium | high |
|---|---|---|---|---|
| 1 zero-shot | 0.57 (0.64) | 0.57 (0.63) | 0.54 (0.63) | 0.54 (0.63) |
| 2 + criteria | 0.69 (0.71) | 0.66 (0.68) | 0.62 (0.67) | 0.62 (0.67) |
| 3 + expert notes | 0.69 (0.71) | 0.69 (0.70) | 0.68 (0.71) | 0.69 (0.71) |

- **The prompt matters; reasoning does not.** No thinking budget beats answering directly under any prompt. With the criteria, full reasoning is worse (accuracy 0.706 vs 0.671, McNemar p = 0.006).
- **The model misses misleading stories.** Zero-shot it flags 15-22% of stories (true share 41%); recall is 0.23-0.32. After medium or high reasoning nearly every error is made with confidence >= 0.9.
- **J-space.** Zero-shot, the verdict score before reasoning predicts the final answer with AUC 0.84-0.90. With the criteria in the prompt it does not (0.54-0.58; 0.39-0.45 with the notes): the verdict forms during reasoning, and the score separates the final answers best mid-trace (0.91-0.94).
- **"Low" is interrupted reasoning.** Natural traces run to about 1,400-1,700 tokens, so the low budget cuts 88-99% of them and medium and high never bind. Stopping the stored high traces at ten points (`cut_sweep.py`) shows the share flagged MISLEADING falling as more thinking is kept: prompt 2 from 57% (no thinking kept) to 21% (finished), prompt 3 from 61% to 32%. Stopping them at token 1,024 reproduces the low level.
- **The model forgives in its final verdict.** It first states a verdict about two-thirds of the way through and keeps it in 99% of traces. Asked to rate each criterion and then give a verdict, it still calls a story TRUE in 30% (prompt 2) and 13% (prompt 3) of the cases where its own ratings fail most criteria (7% and 2% without thinking).
- **Counting the model's ratings.** With the reviewers' own pass mark the counted label is no better than the one-word answer. The model rates more leniently than the reviewers; with a pass mark chosen by cross-validation, high reasoning reaches accuracy 0.74 (prompt 2) and 0.76 (prompt 3) against 0.67 and 0.71 for the one-word answer, and accuracy rises with the reasoning level (prompt 2: 0.69, 0.71, 0.72, 0.74; prompt 3: 0.73, 0.73, 0.75, 0.76). For comparison, the one-word answer without thinking reaches 0.73 and 0.72 when its threshold is tuned the same way.

## Layout

```
scripts/            Python tools
  common.py             prompts, reasoning levels, sampling, rating rules (shared by everything)
  prepare_data.py       builds data/processed/ from the raw downloads
  convert_questions.py  rewrites the yes/no questions of PubMedQA-L as claims
  fakehealth_feedback.py  writes prompt 3's notes (summaries of reviewer notes on 3-star stories)
  generate.py           runs the items through the vLLM server at each reasoning level
  cut_sweep.py          stops stored high traces at ten points and forces the answer
  metrics.py            precision / recall / F1 with bootstrap intervals, McNemar, FP / FN, calibration
  error_reasons.py      keyword tags of the arguments in each thinking trace
  compare_prompts.py    prompts 1-3 on the same stories
  verdict_timeline.py   where in the thinking the verdict is stated, and whether it is kept
  followup_report.py    results of the graded prompts and of the cut sweep
  jlens_core.py         J-lens readout
  jspace_extract.py     J-lens readouts: before reasoning (all items) and along transcripts
  jspace_report.py      J-space statistics, one page per wrong output
  build_report.py       HTML report (text in report_text/)
  build_pdf_report.py   PDF report; also writes every wrong output with its J-space readouts
  build_examples_pdf.py examples: right at low, wrong at high
pipelines/          shell drivers that chain the tools
  run_pipeline.sh       smoke test, then per dataset: generation, metrics, J-lens readouts, J-space report
  run_followups.sh      cut sweep, then the graded prompts
  lib.sh                shared settings; starts and stops the vLLM server
report_text/        hand-written text of the HTML report
docs/               reports and design decisions
data/interim/       small derived files needed to reproduce the prompts
```

Not in the repository (see `.gitignore`): `models/`, `data/raw/`, `data/processed/`, `results/`, `logs/`.

## Setup

**Hardware.** One GPU that holds the 27B model in BF16 (about 56 GB). The runs here used a machine with 121 GB of
unified memory.

**Python 3.12:**

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

**Model and lenses** (about 60 GB):

```bash
hf download Qwen/Qwen3.6-27B --local-dir models/Qwen3.6-27B
hf download neuronpedia/jacobian-lens --include "qwen3.6-27b/*" --local-dir models/lenses
```

The lenses are the pre-fitted J-lens and J++ lens for Qwen3.6-27B from the paper "Verbalizable Representations Form
a Global Workspace in Language Models" (library: https://github.com/anthropics/jacobian-lens). A lens is fitted to
one set of weights; do not reuse it for another model version.

**vLLM server.** Create the container once; the drivers start and stop it by name:

```bash
docker create --name qwen36-vllm --gpus all --network host --ipc host \
  -v "$PWD/models/Qwen3.6-27B:/models/Qwen3.6-27B:ro" nvcr.io/nvidia/vllm:26.05.post1-py3 \
  vllm serve /models/Qwen3.6-27B --served-model-name qwen3.6-27b --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.80 --max-num-seqs 192 \
  --language-model-only --enable-prefix-caching --reasoning-parser qwen3
```

The drivers stop the server before the J-lens steps, because the server and the Hugging Face copy of the model do
not fit in memory together. Their settings (Python interpreter, container name, server address, parallel requests)
can be changed through environment variables, listed at the top of `pipelines/lib.sh`.

**Data**, under `data/raw/`:

| dataset | source | expected path |
|---|---|---|
| FakeHealth | https://github.com/EnyanDai/FakeHealth (`dataset/content`, `dataset/reviews`) | `fakehealth/repo/dataset/` |
| SciFact | https://github.com/allenai/scifact | `scifact/data/claims_{train,dev}.jsonl` |
| Check-COVID | https://github.com/posuer/Check-COVID | `checkcovid/Check-COVID_all.json` |
| PubHealthTab | https://github.com/mubasharaak/PubHealthTab | `pubhealthtab/pubhealthtab.jsonl` |
| PubMedQA-L | https://github.com/pubmedqa/pubmedqa | `pubmedqa/ori_pqal.json` |

Only FakeHealth is needed for the experiments below: `git clone https://github.com/EnyanDai/FakeHealth data/raw/fakehealth/repo`.

**PDF reports** need Chrome or Chromium and the Noto fonts (Noto Sans, Noto Serif, Noto Sans CJK).

## Quick check (about 45 minutes)

Runs the whole pipeline on 20 stories, to confirm that everything is installed:

```bash
cd scripts
python prepare_data.py --datasets fakehealth_demo
../pipelines/run_pipeline.sh fakehealth_demo
python build_report.py --datasets fakehealth_demo --out ../results/report/demo.html
```

Progress is written to `logs/pipeline.log`; the results are in `results/metrics/fakehealth_demo/`,
`results/jspace/fakehealth_demo/report/` and `results/report/demo.html`.

## Running the FakeHealth experiments

```bash
cd scripts
python prepare_data.py --datasets fakehealth,fakehealth_p2,fakehealth_p3,fakehealth_g2,fakehealth_g3

# prompts 1-3: generation at four levels, metrics, J-lens readouts, J-space report (about a day each)
../pipelines/run_pipeline.sh fakehealth fakehealth_p2 fakehealth_p3
python compare_prompts.py
python verdict_timeline.py

# follow-ups: cut sweep and graded prompts (generation only, about 3 days)
../pipelines/run_followups.sh
python followup_report.py

# reports
python build_report.py && python build_pdf_report.py && python build_examples_pdf.py
```

Single steps, for any dataset: `generate.py --dataset <name>`, `metrics.py --dataset <name>`,
`jspace_extract.py prompt|transcripts --dataset <name>`, `jspace_report.py --dataset <name>`.
Every step skips what is already done, so an interrupted run can be started again.

Prompt 3 uses the notes in `data/interim/fakehealth_feedback_summaries.json`. `fakehealth_feedback.py` writes that
file (it needs the server); rerunning it may give slightly different notes.

## Notes

- **Reproducibility.** Each request has a fixed seed, but the server's sampling is not bitwise reproducible, so a rerun gives slightly different traces.
- **Data.** The datasets are not redistributed here. `data/interim/` holds only what the code cannot rebuild exactly: prompt 3's notes, and the PubMedQA-L questions rewritten as claims with their manual corrections.
- **Limits.** The FakeHealth labels rate the quality of the reporting, not whether a claim is true. The low budget measures interrupted reasoning, not brief reasoning. The pass mark for counted ratings was tuned on labelled stories (5-fold cross-validation).

## Reference

Singla et al. (2025), "How can the internal workings of publicly available LLMs lead to differences in judging
health information", is the source of prompts 1-3 (there applied to FakeHealth's HealthRelease press releases
with GPT-4 and Gemini 1.5 Pro).
