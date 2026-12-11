#!/usr/bin/env bash
# After run_reanswer.sh: refresh the J-space transcripts for the structured answers
# (jspace_refresh.py) and rebuild each J-space report. Only datasets whose answers
# were all redone (run_reanswer.sh logged "<ds>: metrics") are refreshed.
# Usage: run_jspace_refresh.sh <pid to wait for> <dataset:cap> [<dataset:cap> ...]
# (cap = the --max-per-group the transcripts were extracted with; 0 = no cap)
set -uo pipefail
cd "$(dirname "$0")/../../scripts"
WAIT_PID=$1
shift
PY=../.venv/bin/python
LOG=../logs
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4  # modest load on the shared machine
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done

if curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; then
  echo "[$(date)] vLLM is still running; the HF model does not fit next to it. Nothing done."
  exit 1
fi
specs=()
for spec in "$@"; do
  ds=${spec%%:*}
  if grep -q "\] $ds: metrics" $LOG/reanswer_queue.log; then
    specs+=("$spec")
  else
    echo "[$(date)] $ds: answers not all redone, skipped"
  fi
done
[ ${#specs[@]} -gt 0 ] || { echo "[$(date)] nothing to refresh"; exit 1; }

echo "[$(date)] refreshing transcripts: ${specs[*]}"
if ! $PY jspace_refresh.py "${specs[@]}" > $LOG/jspace_refresh.log 2>&1; then
  echo "[$(date)] jspace_refresh.py failed, see logs/jspace_refresh.log"
  exit 1
fi
for spec in "${specs[@]}"; do
  ds=${spec%%:*}
  echo "[$(date)] $ds: J-space report"
  $PY jspace_report.py --dataset $ds > $LOG/jspace_report_structured_$ds.log 2>&1 \
    || echo "[$(date)] $ds: jspace_report.py failed"
done
echo "[$(date)] done"
