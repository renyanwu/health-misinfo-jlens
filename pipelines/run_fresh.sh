#!/usr/bin/env bash
# From-scratch run of every dataset with structured answers (2 Nov 2026):
# a smoke test, then per dataset the full pipeline of run_dataset_pipeline.sh
# (generation with --structured -> metrics -> J-lens pre-reasoning readouts ->
# transcripts -> J-space report). Finished jobs in results/generations/<dataset> are
# skipped, so move earlier outputs away before rerunning a dataset (run 1 is kept in
# results/*_run1 and results/*_freeform).
# Usage: run_fresh.sh <dataset:cap> [<dataset:cap> ...]   (cap = --max-per-group, 0 = all)
set -uo pipefail
cd "$(dirname "$0")/../scripts"
PY=../.venv/bin/python
R=../results
LOG=../logs
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4  # modest load on the shared machine

echo "[$(date)] starting vLLM"
sg docker -c "docker start qwen36-vllm" > /dev/null
until curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; do sleep 10; done
echo "[$(date)] vLLM ready"

# Smoke test on the first dataset: 3 claims x 4 conditions from scratch; every answer
# must be exactly one label.
SMOKE=$R/fresh_smoke  # kept as evidence; recreated on every run
rm -rf "$SMOKE"
$PY generate.py --dataset "${1%%:*}" --conditions off,low,medium,high --structured --limit 3 \
  --out-dir "$SMOKE" --concurrency 8 > $LOG/fresh_smoke.log 2>&1
if ! $PY -c "
import json, sys
rows = [json.loads(l) for c in ('off', 'low', 'medium', 'high') for l in open('$SMOKE/' + c + '.jsonl')]
for r in rows:
    print(r['condition'], r.get('think_end'), r.get('n_think_tokens'), repr(r['answer_text']), r['answer_finish'], r['answer_mode'])
ok = len(rows) == 12 and all(r['answer_mode'] == 'choice' and r['answer_text'] in ('TRUE', 'MISLEADING')
                             and r['answer_finish'] == 'stop' for r in rows)
ok = ok and all((r['condition'] == 'off') == (not r['think_ids']) for r in rows)
sys.exit(0 if ok else 1)
" >> $LOG/fresh_smoke.log 2>&1; then
  echo "[$(date)] smoke test FAILED, see logs/fresh_smoke.log"
  sg docker -c "docker stop qwen36-vllm" > /dev/null
  exit 1
fi
echo "[$(date)] smoke test passed"

for spec in "$@"; do
  ds=${spec%%:*}
  cap=${spec##*:}
  echo "[$(date)] $ds (transcripts: cap $cap per condition)"
  # one failing dataset does not stop the next
  ../pipelines/run_dataset_pipeline.sh "$ds" "$cap" > $LOG/pipeline_$ds.log 2>&1 || echo "[$(date)] $ds pipeline failed"
done
echo "[$(date)] all done"
