#!/usr/bin/env bash
# Queued after run_all.sh: repair pass, then the problog_v2 condition (clarified CPT rule).
cd "$(dirname "$0")"
PY=.venv/bin/python
while pgrep -f run_all.sh >/dev/null; do sleep 60; done
echo "=== main grid finished $(date)"
./repair.sh
for M in qwen3.5:35b-a3b qwen3.5:9b; do
  $PY src/run.py --model $M --method problog_v2 --dataset blind --per-group 10
  $PY src/run.py --model $M --method problog_v2 --dataset ext --per-group 4
done
echo "=== AFTER_MAIN_DONE $(date)"
