#!/usr/bin/env bash
# Main experiment grid, in priority order. Every step is resumable: re-running this script skips
# finished items (results are appended per item to results/*.jsonl). Launch with
#   setsid nohup ./run_all.sh > logs/run_all.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
PY=.venv/bin/python
BIG=qwen3.5:35b-a3b
SMALL=qwen3.5:9b

full() {   # model method  -> BLInD 10/depth (90) + extension 4/group (128)
  $PY src/run.py --model "$1" --method "$2" --dataset blind --per-group 10
  $PY src/run.py --model "$1" --method "$2" --dataset ext --per-group 4
}
subset() { # model method  -> BLInD 5/depth (45) + extension 2/group (64); a subset of `full`
  $PY src/run.py --model "$1" --method "$2" --dataset blind --per-group 5
  $PY src/run.py --model "$1" --method "$2" --dataset ext --per-group 2
}

echo "=== start $(date)"
full   $BIG   pluck
full   $BIG   problog
full   $SMALL pluck
full   $SMALL problog
subset $BIG   direct
subset $SMALL direct
subset $BIG   pluck_noskill
echo "=== ALL_DONE $(date)"
