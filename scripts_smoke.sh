#!/usr/bin/env bash
# Smoke test: dev split only (never the evaluation items).
cd "$(dirname "$0")"
PY=.venv/bin/python
for model in qwen3.5:9b qwen3.5:35b-a3b; do
  for method in pluck problog direct; do
    $PY src/run.py --model $model --method $method --dataset blind --split dev --per-group 1 --groups 2,6,10 \
        --out results/smoke/blind__${method}__${model/:/_}.jsonl
    $PY src/run.py --model $model --method $method --dataset ext --split dev --per-group 1 --levels 0,3 \
        --out results/smoke/ext__${method}__${model/:/_}.jsonl
  done
done
echo SMOKE_DONE
