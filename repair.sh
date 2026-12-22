#!/usr/bin/env bash
# Repair pass: re-runs every step of run_all.sh; finished items are skipped, so this only
# re-runs items whose last record has an infrastructure error (e.g. an HTTP 500 from Ollama).
# Run after run_all.sh finishes.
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

echo "=== repair start $(date)"
full   $BIG   pluck
full   $BIG   problog
full   $SMALL pluck
full   $SMALL problog
subset $BIG   direct
subset $SMALL direct
# pluck_noskill moved to noskill_last.sh (runs last; ~230 s/item)
echo "=== REPAIR_DONE $(date)"
