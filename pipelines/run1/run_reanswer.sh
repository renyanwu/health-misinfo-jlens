#!/usr/bin/env bash
# Redo the answer step of finished runs with structured output: the answer is
# constrained to TRUE / MISLEADING (generate.py --structured); prompt, thinking
# and seed stay the same. Then recompute metrics and error reasons.
# The free-form runs and metrics are kept in results/generations_freeform/ and
# results/metrics_freeform/. J-space readouts are refreshed separately.
# Usage: run_reanswer.sh <pid to wait for> <dataset> [<dataset> ...]
# (waits on a known PID with kill -0: a pgrep pattern would match this script)
set -uo pipefail
cd "$(dirname "$0")/../../scripts"
WAIT_PID=$1
shift
PY=../.venv/bin/python
R=../results
LOG=../logs
CONC=${CONC:-32}  # modest load on the shared machine
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done

echo "[$(date)] starting vLLM"
sg docker -c "docker start qwen36-vllm" > /dev/null
until curl -sf -m 5 http://127.0.0.1:8000/health > /dev/null; do sleep 10; done
echo "[$(date)] vLLM ready"

# Smoke test on answers that were cut off mid-reasoning: each must now be exactly one
# label, otherwise the server ignored the constraint and nothing is replaced.
SMOKE=$R/reanswer_smoke  # kept as evidence; recreated on every run
rm -rf "$SMOKE"
mkdir -p "$SMOKE/src"
SRC=$R/generations_freeform/scifact
[ -d "$SRC" ] || SRC=$R/generations/scifact
$PY -c "
import json, sys
rows = [json.loads(l) for l in open('$SRC/low.jsonl')]
rows = [r for r in rows if r.get('verdict') not in ('TRUE', 'MISLEADING')][:8]
with open('$SMOKE/src/low.jsonl', 'w') as f:
    f.writelines(json.dumps(r) + '\n' for r in rows)
"
$PY generate.py --dataset scifact --conditions low --structured --reanswer-from "$SMOKE/src" \
  --out-dir "$SMOKE/out" --concurrency 8 >> $LOG/reanswer_smoke.log 2>&1
if ! $PY -c "
import json, sys
rows = [json.loads(l) for l in open('$SMOKE/out/low.jsonl')]
for r in rows:
    print(repr(r['answer_text']), r['answer_finish'], round(r.get('p_misleading', -1), 3), 'was:', repr(r['free_answer_text'][:60]))
n = len({json.loads(l)['uid'] for l in open('$SMOKE/src/low.jsonl')})
ok = n > 0 and len(rows) == n and all(r['answer_text'] in ('TRUE', 'MISLEADING') and r['answer_finish'] == 'stop' for r in rows)
sys.exit(0 if ok else 1)
" >> $LOG/reanswer_smoke.log 2>&1; then
  echo "[$(date)] smoke test FAILED, see logs/reanswer_smoke.log; nothing replaced"
  sg docker -c "docker stop qwen36-vllm" > /dev/null
  exit 1
fi
echo "[$(date)] smoke test passed"

for ds in "$@"; do
  echo "[$(date)] $ds: structured answers"
  if [ ! -d $R/generations_freeform/$ds ]; then
    mkdir -p $R/generations_freeform
    mv $R/generations/$ds $R/generations_freeform/$ds && mkdir -p $R/generations/$ds
  fi
  # The second pass picks up any job that failed in the first.
  for pass in 1 2; do
    $PY generate.py --dataset $ds --structured --reanswer-from $R/generations_freeform/$ds \
      --out-dir $R/generations/$ds --concurrency $CONC --log-every 200 >> $LOG/reanswer_$ds.log 2>&1
  done
  if $PY -c "
import json, sys
from pathlib import Path
bad = 0
for c in ('off', 'low', 'medium', 'high'):
    old = {json.loads(l)['uid'] for l in open('$R/generations_freeform/$ds/' + c + '.jsonl')}
    p = Path('$R/generations/$ds/' + c + '.jsonl')
    new = [json.loads(l) for l in open(p)] if p.exists() else []
    ok = {r['uid'] for r in new if r.get('answer_mode') == 'choice' and r['answer_text'] in ('TRUE', 'MISLEADING')}
    print('$ds', c, 'stored', len(old), 'structured', len(ok), 'missing', len(old - ok))
    bad += len(old - ok)
sys.exit(1 if bad else 0)
" >> $LOG/reanswer_$ds.log 2>&1; then
    [ -d $R/metrics_freeform/$ds ] || { mkdir -p $R/metrics_freeform; cp -r $R/metrics/$ds $R/metrics_freeform/$ds; }
    echo "[$(date)] $ds: metrics"
    $PY metrics.py --dataset $ds > $LOG/metrics_structured_$ds.log 2>&1
    $PY error_reasons.py --dataset $ds > $LOG/error_reasons_structured_$ds.log 2>&1
  else
    echo "[$(date)] $ds: incomplete (see logs/reanswer_$ds.log), metrics not recomputed"
  fi
done

echo "[$(date)] stopping vLLM"
sg docker -c "docker stop qwen36-vllm" > /dev/null
echo "[$(date)] done"
