#!/usr/bin/env bash
# Replication on Check-COVID, run after the SciFact pipeline (see run_all.sh):
# start vLLM -> generation -> metrics -> stop vLLM -> J-lens pre-reasoning readouts
# -> transcripts -> J-space report.
set -euo pipefail
cd "$(dirname "$0")/../../scripts"
PY=../.venv/bin/python
LOG=../logs
CONC=${CONC:-32}  # modest load on the shared machine

echo "[$(date)] starting vLLM"
sg docker -c "docker start qwen36-vllm" > /dev/null
until curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; do sleep 10; done
echo "[$(date)] vLLM ready"

# The second pass picks up any job that failed in the first.
for pass in 1 2; do
  $PY generate.py --dataset checkcovid --conditions off,low,medium,high --concurrency $CONC --log-every 100 >> $LOG/gen_checkcovid.log 2>&1
done

echo "[$(date)] metrics"
$PY metrics.py --dataset checkcovid > $LOG/metrics_checkcovid.log 2>&1
$PY error_reasons.py --dataset checkcovid > $LOG/error_reasons_checkcovid.log 2>&1

echo "[$(date)] stopping vLLM"
sg docker -c "docker stop qwen36-vllm" > /dev/null

echo "[$(date)] J-lens: pre-reasoning readouts"
$PY jspace_extract.py prompt --dataset checkcovid > $LOG/jspace_prompt_checkcovid.log 2>&1

echo "[$(date)] J-lens: transcripts"
# replication: a random 100 discordant outputs per condition (+ matched controls) is enough for the trajectories
$PY jspace_extract.py transcripts --dataset checkcovid --lenses jlens --max-per-group 100 > $LOG/jspace_transcripts_checkcovid.log 2>&1

echo "[$(date)] J-space report"
$PY jspace_report.py --dataset checkcovid > $LOG/jspace_report_checkcovid.log 2>&1
echo "[$(date)] done"
