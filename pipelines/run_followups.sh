#!/usr/bin/env bash
# The follow-up runs on FakeHealth (generation only, no J-lens steps):
#   1. cut sweep: the stored high traces of prompts 1-3 stopped at ten points of the
#      thinking (cut_sweep.py); needs the results of run_pipeline.sh for those prompts;
#   2. graded prompts: prompts 2 and 3 with a rating per criterion instead of one word
#      (fakehealth_g2 / fakehealth_g3).
# Finished items are skipped, so a run can be restarted.
#
# Usage: run_followups.sh
# Logs: logs/followups.log (progress), logs/cut_sweep.log, logs/gen_<dataset>.log
set -euo pipefail
source "$(dirname "$0")/lib.sh"
exec > >(tee -a $LOG/followups.log) 2>&1

start_vllm
say "cut sweep"
$PY cut_sweep.py --base-url "$VLLM_URL" --concurrency $CONC >> $LOG/cut_sweep.log 2>&1 \
  || $PY cut_sweep.py --base-url "$VLLM_URL" --concurrency $CONC >> $LOG/cut_sweep.log 2>&1
for ds in fakehealth_g2 fakehealth_g3; do
  say "$ds: off, high"
  generate $ds off,high
done
for ds in fakehealth_g2 fakehealth_g3; do
  say "$ds: low, medium"
  generate $ds low,medium
done
stop_vllm
say "all done"
