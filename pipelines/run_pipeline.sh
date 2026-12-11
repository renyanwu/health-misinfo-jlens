#!/usr/bin/env bash
# The full pipeline, one dataset after the other:
#   a smoke test (3 items at every reasoning level), then per dataset
#   generation -> metrics -> J-lens readouts before reasoning -> J-lens transcripts
#   -> J-space report.
# The vLLM server runs during the generation and is stopped for the J-lens steps, which
# load the model themselves. Finished items are skipped, so a run can be restarted.
#
# Usage: run_pipeline.sh <dataset>[:<cap>] [<dataset>[:<cap>] ...]
#   cap = at most this many wrong outputs per reasoning level get a J-lens transcript
#         (0 or omitted = all of them)
# Logs: logs/pipeline.log (progress), logs/<step>_<dataset>.log
set -euo pipefail
source "$(dirname "$0")/lib.sh"
[ $# -gt 0 ] || { echo "usage: $0 <dataset>[:<cap>] ..."; exit 1; }
exec > >(tee -a $LOG/pipeline.log) 2>&1

first=${1%%:*}
start_vllm
SMOKE=../results/smoke  # recreated on every run
rm -rf "$SMOKE"
if ! $PY generate.py --dataset "$first" --limit 3 --out-dir "$SMOKE" --base-url "$VLLM_URL" --concurrency 12 > $LOG/smoke.log 2>&1 \
   || [ "$(cat "$SMOKE"/*.jsonl | wc -l)" -ne 12 ]; then
  say "smoke test FAILED, see logs/smoke.log"
  stop_vllm
  exit 1
fi
say "smoke test passed"

for spec in "$@"; do
  ds=${spec%%:*}
  cap=0
  [[ "$spec" == *:* ]] && cap=${spec##*:}
  say "$ds: generation"
  curl -sf -m 5 "$VLLM_URL/health" > /dev/null || start_vllm
  generate "$ds" off,low,medium,high
  say "$ds: metrics"
  $PY metrics.py --dataset "$ds" > $LOG/metrics_$ds.log 2>&1
  $PY error_reasons.py --dataset "$ds" > $LOG/error_reasons_$ds.log 2>&1
  stop_vllm
  say "$ds: J-lens readouts before reasoning"
  $PY jspace_extract.py prompt --dataset "$ds" > $LOG/jspace_prompt_$ds.log 2>&1
  say "$ds: J-lens transcripts"
  $PY jspace_extract.py transcripts --dataset "$ds" --lenses jlens --max-per-group "$cap" > $LOG/jspace_transcripts_$ds.log 2>&1
  say "$ds: J-space report"
  $PY jspace_report.py --dataset "$ds" > $LOG/jspace_report_$ds.log 2>&1
  say "$ds: done"
done
say "all done"
