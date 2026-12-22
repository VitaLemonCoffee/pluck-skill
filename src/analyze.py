"""Summarise result JSONL files.

Usage: python src/analyze.py results/*.jsonl [--by group|family|level] [--pair A.jsonl B.jsonl]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from statistics import mean


def load(path):
    """Records of a results file, keeping only the last record per item id."""
    last = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            last[r["id"]] = r
    return list(last.values())


def summarize(recs):
    n = len(recs)
    tool = [r for r in recs if r["method"] != "direct"]
    return {
        "n": n,
        "acc": mean(r["correct"] for r in recs) if n else float("nan"),
        "answered": mean(r["answer"] is not None for r in recs) if n else float("nan"),
        "runs_ok": mean(r["last_tool_value"] is not None for r in tool) if tool else float("nan"),
        "first_ok": mean(bool(r["first_tool_ok"]) for r in tool) if tool else float("nan"),
        # answer stated although no solver run succeeded (tool methods only)
        "unsupported": mean(r["answer_source"] == "stated" and r["last_tool_value"] is None for r in tool) if tool else float("nan"),
        "calls": mean(r["tool_calls"] for r in recs) if n else float("nan"),
        "out_tok": mean(r["output_tokens"] for r in recs) if n else float("nan"),
        "wall_s": mean(r["wall_secs"] for r in recs) if n else float("nan"),
        "solver_s": mean(r["solver_secs"] for r in recs) if n else float("nan"),
        "timeouts": sum(r["solver_timeouts"] for r in recs),
        "errors": sum(r["error"] is not None for r in recs),
    }


def key_of(r, by):
    g = str(r["group"])
    if by == "family" and "-L" in g:
        return g.split("-L")[0]
    if by == "level" and "-L" in g:
        return "L" + g.split("-L")[1]
    if by == "dataset":
        return r["dataset"]
    return g


def fmt(s):
    f = lambda x: "  -  " if isinstance(x, float) and math.isnan(x) else (f"{x:5.2f}" if isinstance(x, float) else f"{x:5d}")
    return (f"n={s['n']:4d} acc={f(s['acc'])} answered={f(s['answered'])} runs_ok={f(s['runs_ok'])} "
            f"first_ok={f(s['first_ok'])} unsupported={f(s['unsupported'])} calls={f(s['calls'])} out_tok={s['out_tok']:7.0f} "
            f"wall={s['wall_s']:6.1f}s solver={s['solver_s']:5.2f}s timeouts={s['timeouts']} errors={s['errors']}")


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired correctness (dicts id -> bool)."""
    ids = set(a) & set(b)
    b01 = sum(1 for i in ids if not a[i] and b[i])
    b10 = sum(1 for i in ids if a[i] and not b[i])
    n = b01 + b10
    if n == 0:
        return len(ids), b10, b01, 1.0
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)
    return len(ids), b10, b01, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--by", default="", choices=["", "group", "family", "level", "dataset"])
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    for path in a.files:
        recs = load(path)
        if not recs:
            continue
        print(f"\n== {os.path.basename(path)}")
        print("   ALL  " + fmt(summarize(recs)))
        if a.by:
            groups = defaultdict(list)
            for r in recs:
                groups[key_of(r, a.by)].append(r)
            for g in sorted(groups, key=lambda x: (len(x), x)):
                print(f"   {g:<16}" + fmt(summarize(groups[g])))
    if a.pair:
        A = {r["id"]: r["correct"] for r in load(a.pair[0])}
        B = {r["id"]: r["correct"] for r in load(a.pair[1])}
        n, only_a, only_b, p = mcnemar(A, B)
        print(f"\npaired on {n} items: only A correct={only_a}, only B correct={only_b}, McNemar p={p:.4f}")


if __name__ == "__main__":
    main()
