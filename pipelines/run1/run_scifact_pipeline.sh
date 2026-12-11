#!/usr/bin/env bash
# SciFact: generation (resumable, needs the vLLM container up) -> metrics -> free the GPU
# -> J-lens extraction -> J-space report. Steps run in sequence; no process polling.
set -euo pipefail
cd "$(dirname "$0")/../../scripts"
PY=../.venv/bin/python
LOG=../logs
CONC=${CONC:-32}  # modest load on the shared machine

echo "[$(date)] generation (skips finished jobs)"
$PY generate.py --dataset scifact --conditions off,low,medium,high --concurrency $CONC --log-every 100 >> $LOG/gen_scifact.log 2>&1

echo "[$(date)] metrics"
$PY metrics.py --dataset scifact > $LOG/metrics_scifact.log 2>&1
$PY error_reasons.py --dataset scifact > $LOG/error_reasons_scifact.log 2>&1

echo "[$(date)] stopping vLLM to free memory for the HF model"
sg docker -c "docker stop qwen36-vllm" > /dev/null

echo "[$(date)] J-lens: pre-reasoning readouts for every claim"
$PY jspace_extract.py prompt --dataset scifact > $LOG/jspace_prompt_scifact.log 2>&1

echo "[$(date)] J-lens: transcripts (discordant + matched concordant controls)"
$PY jspace_extract.py transcripts --dataset scifact --lenses jlens > $LOG/jspace_transcripts_scifact.log 2>&1

echo "[$(date)] J-space report"
$PY jspace_report.py --dataset scifact > $LOG/jspace_report_scifact.log 2>&1
echo "[$(date)] done"
