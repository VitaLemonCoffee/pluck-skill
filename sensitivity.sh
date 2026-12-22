#!/bin/bash
# Output-cap sensitivity: re-run only items that hit num_predict=8192, with NUM_PREDICT=16384.
# Waits for after_main.sh to finish. Resumable. Results in results/sens16k/.
cd "$(dirname "$0")"
while pgrep -f "after_main.sh" >/dev/null; do sleep 60; done
mkdir -p results/sens16k
export NUM_PREDICT=16384
for model in qwen3.5:35b-a3b qwen3.5:9b; do
  tag=${model//:/_}
  for method in problog pluck; do
    for ds in blind ext; do
      src=results/${ds}__${method}__${tag}__think-true.jsonl
      [ -f "$src" ] || continue
      ids=results/sens16k/${ds}__${method}__${tag}.ids
      .venv/bin/python src/cap_ids.py "$src" > "$ids"
      n=$(wc -l < "$ids"); echo "=== $model $method $ds: $n capped items"
      [ "$n" -gt 0 ] || continue
      pg=10; [ "$ds" = ext ] && pg=4
      .venv/bin/python src/run.py --model $model --method $method --dataset $ds --per-group $pg \
        --ids "$ids" --out results/sens16k/${ds}__${method}__${tag}__think-true.jsonl
    done
  done
done
echo "=== SENS_DONE"
