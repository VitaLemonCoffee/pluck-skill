#!/usr/bin/env bash
# Smoke test v2 (updated skills, 6-call budget): 35B model, dev split only.
cd "$(dirname "$0")"
PY=.venv/bin/python
M=qwen3.5:35b-a3b
for method in pluck problog direct; do
  $PY src/run.py --model $M --method $method --dataset blind --split dev --per-group 1 --groups 2,6,10 \
      --out results/smoke/blind__${method}__${M/:/_}.jsonl
  $PY src/run.py --model $M --method $method --dataset ext --split dev --per-group 1 --levels 3 \
      --out results/smoke/ext__${method}__${M/:/_}.jsonl
done
echo SMOKE2_DONE
