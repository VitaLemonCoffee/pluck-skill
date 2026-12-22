#!/bin/bash
# pluck_noskill ablation, moved to the end of the queue (it is slow: ~230 s/item, mostly failed runs).
# Waits for sensitivity.sh. Resumable; can be cut short — BLInD first, then ext.
cd "$(dirname "$0")"
while pgrep -f "sensitivity.sh|after_main.sh|run_all.sh" >/dev/null; do sleep 60; done
.venv/bin/python src/run.py --model qwen3.5:35b-a3b --method pluck_noskill --dataset blind --per-group 5
.venv/bin/python src/run.py --model qwen3.5:35b-a3b --method pluck_noskill --dataset ext --per-group 2
echo "=== NOSKILL_DONE $(date)"
