#!/usr/bin/env bash
# Full pipeline for one more dataset, same steps as run1/run_checkcovid_pipeline.sh:
# start vLLM -> generation -> metrics -> stop vLLM -> J-lens pre-reasoning readouts
# -> transcripts -> J-space report. Answers use structured output (TRUE / MISLEADING).
# Usage: run_dataset_pipeline.sh <dataset> [max discordant transcripts per condition]
set -euo pipefail
cd "$(dirname "$0")/../scripts"
DS=$1
MAX_PER_GROUP=${2:-100}
PY=../.venv/bin/python
LOG=../logs
CONC=${CONC:-32}  # modest load on the shared machine

echo "[$(date)] $DS: starting vLLM"
sg docker -c "docker start qwen36-vllm" > /dev/null
until curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; do sleep 10; done
echo "[$(date)] vLLM ready"

# The second pass picks up any job that failed in the first.
for pass in 1 2; do
  $PY generate.py --dataset $DS --conditions off,low,medium,high --structured --concurrency $CONC --log-every 100 >> $LOG/gen_$DS.log 2>&1
done

echo "[$(date)] metrics"
$PY metrics.py --dataset $DS > $LOG/metrics_$DS.log 2>&1
$PY error_reasons.py --dataset $DS > $LOG/error_reasons_$DS.log 2>&1

echo "[$(date)] stopping vLLM"
sg docker -c "docker stop qwen36-vllm" > /dev/null

echo "[$(date)] J-lens: pre-reasoning readouts"
$PY jspace_extract.py prompt --dataset $DS > $LOG/jspace_prompt_$DS.log 2>&1

echo "[$(date)] J-lens: transcripts"
$PY jspace_extract.py transcripts --dataset $DS --lenses jlens --max-per-group $MAX_PER_GROUP > $LOG/jspace_transcripts_$DS.log 2>&1

echo "[$(date)] J-space report"
$PY jspace_report.py --dataset $DS > $LOG/jspace_report_$DS.log 2>&1
echo "[$(date)] $DS done"
