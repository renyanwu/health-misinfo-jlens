# Shared by the drivers: paths, and starting / stopping the vLLM server.
# The drivers run from scripts/ and expect a docker container that serves the model
# (README, "Setup"). Settings can be overridden through the environment:
#   PY              Python interpreter           (default: ../.venv/bin/python)
#   VLLM_CONTAINER  name of the server container (default: qwen36-vllm)
#   VLLM_URL        address of the server        (default: http://127.0.0.1:8000)
#   CONC            parallel requests            (default: 32)
cd "$(dirname "${BASH_SOURCE[0]}")/../scripts"
PY=${PY:-../.venv/bin/python}
VLLM_CONTAINER=${VLLM_CONTAINER:-qwen36-vllm}
VLLM_URL=${VLLM_URL:-http://127.0.0.1:8000}
CONC=${CONC:-32}
LOG=../logs
mkdir -p $LOG
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

say () { echo "[$(date '+%F %T')] $*"; }

dk () {  # docker, through the docker group when this shell is not in it
  if docker info > /dev/null 2>&1; then docker "$@"; else sg docker -c "docker $*"; fi
}

start_vllm () {
  say "starting vLLM"
  dk start "$VLLM_CONTAINER" > /dev/null
  for _ in $(seq 360); do  # up to an hour: loading the weights takes a few minutes
    if curl -sf -m 5 "$VLLM_URL/health" > /dev/null; then say "vLLM ready"; return 0; fi
    sleep 10
  done
  say "vLLM did not come up at $VLLM_URL (docker logs $VLLM_CONTAINER)"
  return 1
}

stop_vllm () {
  say "stopping vLLM"
  dk stop "$VLLM_CONTAINER" > /dev/null
}

generate () {  # dataset, conditions; finished items are skipped, so the second pass retries failed ones
  $PY generate.py --dataset "$1" --conditions "$2" --base-url "$VLLM_URL" --concurrency $CONC --log-every 100 >> $LOG/gen_$1.log 2>&1 \
    || $PY generate.py --dataset "$1" --conditions "$2" --base-url "$VLLM_URL" --concurrency $CONC --log-every 100 >> $LOG/gen_$1.log 2>&1
}
