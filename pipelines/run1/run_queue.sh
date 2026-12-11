#!/usr/bin/env bash
# Run more datasets one after the other once an earlier job has finished.
# Usage: run_queue.sh <pid to wait for> <dataset> [<dataset> ...]
# (waits on a known PID with kill -0: a pgrep pattern would match this script)
set -uo pipefail
cd "$(dirname "$0")/../../scripts"
WAIT_PID=$1
shift
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
for ds in "$@"; do
  # one failing dataset does not stop the next
  ../pipelines/run_dataset_pipeline.sh "$ds" > ../logs/pipeline_$ds.log 2>&1 || echo "[$(date)] $ds pipeline failed" >> ../logs/pipeline_$ds.log
done
