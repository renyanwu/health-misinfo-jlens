#!/usr/bin/env bash
# Follow-up runs agreed with the partner on 22 Nov 2026 (generation only, no J-space):
#   1. prompts 2 and 3 with a rating per criterion instead of one word
#      (fakehealth_g2 / fakehealth_g3); the label is counted from the ratings;
#   2. the stored high traces stopped at ten points of the thinking (cut_sweep.py).
# Order: step 2 (fast), step 1 without thinking and with high reasoning, then step 1 at low
# and medium, so the main results come first. Finished jobs are skipped on a rerun.
# Usage: run_followups.sh > ../logs/followups.log 2>&1   (the Nov 2026 run logged to logs/next_steps.log)
set -uo pipefail
cd "$(dirname "$0")/../scripts"
PY=../.venv/bin/python
LOG=../logs
CONC=${CONC:-32}  # modest load on the shared machine
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

echo "[$(date)] starting vLLM"
sg docker -c "docker start qwen36-vllm" > /dev/null
until curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; do sleep 10; done
echo "[$(date)] vLLM ready"

gen () {  # dataset, conditions; the second pass picks up any job that failed in the first
  for pass in 1 2; do
    $PY generate.py --dataset "$1" --conditions "$2" --structured --concurrency $CONC --log-every 100 >> $LOG/gen_$1.log 2>&1
  done
}

echo "[$(date)] cut sweep"
for pass in 1 2; do
  $PY cut_sweep.py --concurrency $CONC >> $LOG/cut_sweep.log 2>&1
done
echo "[$(date)] cut sweep done"

for ds in fakehealth_g2 fakehealth_g3; do
  echo "[$(date)] $ds: off, high"
  gen $ds off,high
done
echo "[$(date)] step 1 (off, high) done"

for ds in fakehealth_g2 fakehealth_g3; do
  echo "[$(date)] $ds: low, medium"
  gen $ds low,medium
done

echo "[$(date)] stopping vLLM"
sg docker -c "docker stop qwen36-vllm" > /dev/null
echo "[$(date)] all done"
