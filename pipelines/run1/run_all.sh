#!/usr/bin/env bash
# SciFact pipeline, then the Check-COVID replication, one after the other.
set -euo pipefail
cd "$(dirname "$0")/../../scripts"
../pipelines/run1/run_scifact_pipeline.sh > ../logs/pipeline_scifact.log 2>&1
../pipelines/run1/run_checkcovid_pipeline.sh > ../logs/pipeline_checkcovid.log 2>&1
