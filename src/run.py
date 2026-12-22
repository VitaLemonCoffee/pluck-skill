"""Run an experiment condition over a dataset and append results to a JSONL file (resumable).

Examples
  python src/run.py --model qwen3.5:9b --method pluck --dataset blind --per-group 2
  python src/run.py --model qwen3.5:35b-a3b --method problog --dataset ext --per-group 1 --levels 0,3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import solve  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 0.01


def load_blind():
    csv.field_size_limit(10 ** 9)
    path = os.path.join(ROOT, "external", "BLInD", "datasets", "Base_1000_examples.csv")
    items = []
    for i, r in enumerate(csv.DictReader(open(path))):
        items.append({"id": f"blind-{i}", "group": int(r["depth"]), "context": r["contexts"].strip(),
                      "query": r["query"].strip(), "answer": float(r["answers"])})
    return items


def load_ext():
    items = []
    for line in open(os.path.join(ROOT, "data", "ext.jsonl")):
        it = json.loads(line)
        it["group"] = f"{it['family']}-L{it['level']}"
        items.append(it)
    return items


def select(items, per_group, seed=0, groups=None, split="test"):
    """Stratified sample: the first `per_group` items of each group after a seeded shuffle
    (split=test), or the last `per_group` (split=dev, used for smoke tests / skill tuning).
    Using a fixed seed means a larger per_group is a superset of a smaller one."""
    rng = random.Random(seed)
    by = {}
    for it in items:
        by.setdefault(it["group"], []).append(it)
    out = []
    for g in sorted(by, key=str):
        if groups and str(g) not in groups:
            continue
        xs = by[g][:]
        rng.shuffle(xs)
        out += xs[:per_group] if split == "test" else xs[::-1][:per_group]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", required=True, choices=["direct", "pluck", "problog", "problog_v2", "pluck_noskill"])
    ap.add_argument("--dataset", required=True, choices=["blind", "ext"])
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--groups", default="", help="comma-separated subset of groups (depths for blind, family-Llevel for ext)")
    ap.add_argument("--levels", default="", help="ext only: comma-separated levels to keep, e.g. 0,3")
    ap.add_argument("--think", default="true", help="true/false/low/medium/high")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--out", default="")
    ap.add_argument("--ids", default="", help="file with one item id per line; keep only those (applied after --per-group)")
    a = ap.parse_args()

    think = {"true": True, "false": False}.get(a.think, a.think)
    items = load_blind() if a.dataset == "blind" else load_ext()
    groups = set(a.groups.split(",")) if a.groups else None
    sel = select(items, a.per_group, groups=groups, split=a.split)
    if a.levels:
        keep = {int(x) for x in a.levels.split(",")}
        sel = [it for it in sel if it.get("level") in keep]
    if a.ids:
        keep_ids = {l.strip() for l in open(a.ids) if l.strip()}
        sel = [it for it in sel if it["id"] in keep_ids]

    tag = a.model.replace(":", "_").replace("/", "_")
    out = a.out or os.path.join(ROOT, "results", f"{a.dataset}__{a.method}__{tag}__think-{a.think}.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        # items whose last record has an infrastructure error (e.g. HTTP 500) are re-run
        last = {}
        for l in open(out):
            if l.strip():
                r = json.loads(l)
                last[r["id"]] = r
        done = {i for i, r in last.items() if r.get("error") is None}
    todo = [it for it in sel if it["id"] not in done]
    print(f"{len(sel)} selected, {len(done)} already done, {len(todo)} to run -> {out}", flush=True)

    def one(it):
        q = f"{it['context']}\n\n{it['query']}"
        rec = solve(q, a.model, a.method, think=think)
        rec.update({"id": it["id"], "group": it["group"], "gold": it["answer"], "dataset": a.dataset,
                    "think": a.think})
        rec["abs_err"] = None if rec["answer"] is None else abs(rec["answer"] - it["answer"])
        rec["correct"] = rec["abs_err"] is not None and rec["abs_err"] <= TOL
        return rec

    t0, n_ok = time.time(), 0
    with open(out, "a") as f, ThreadPoolExecutor(a.parallel) as ex:
        for i, rec in enumerate(ex.map(one, todo)):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_ok += rec["correct"]
            print(f"[{i + 1}/{len(todo)}] {rec['id']:<22} gold={rec['gold']:.4f} ans={rec['answer']} "
                  f"ok={rec['correct']} tools={rec['tool_calls']} err={rec['tool_errors']} "
                  f"tok={rec['output_tokens']} wall={rec['wall_secs']:.0f}s src={rec['answer_source']}"
                  + (f" ERROR={rec['error']}" if rec['error'] else ""), flush=True)
    if todo:
        print(f"done: {n_ok}/{len(todo)} correct, {time.time() - t0:.0f}s total", flush=True)


if __name__ == "__main__":
    main()
