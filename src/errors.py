"""Classify the solver errors the models hit, per language/model.

Usage: python src/errors.py results/*.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict

RULES = [
    ("time/memory limit", r"time limit|memory limit|ran for more than|exceeded its|exceeded the memory"),
    ("recursion limit", r"recursed too deeply"),
    ("no answer query", r"no query named|no `query|contains no `query"),
    ("mutation / Python statement", r"no effect in a pure language|\+=|append|`for` is a keyword|`while`|expected an expression, found `=`"),
    ("undefined name/predicate", r"unknown name|UnknownClause|No clauses found"),
    ("groundness / call mode", r"NonGround|CallModeError|Invalid argument types|instantiat"),
    ("type error", r"cannot combine|type|TypeError|expects? a"),
    ("negative cycle", r"NegativeCycle"),
    ("built-in redefinition", r"AccessError|overwrite built-in"),
    ("syntax", r"ParseError|UnexpectedCharacter|Unmatched|expected|unexpected|is a keyword|error \(line"),
]


def classify(msg: str) -> str:
    for name, pat in RULES:
        if re.search(pat, msg):
            return name
    return "other"


def main(paths):
    by = defaultdict(Counter)
    calls = Counter()
    for p in paths:
        last = {}
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                last[r["id"]] = r
        for r in last.values():
            if r["method"] == "direct":
                continue
            key = f"{r['method']} / {r['model']}"
            for t in r["turns"]:
                for c in t["tool_calls"]:
                    calls[key] += 1
                    if not c["ok"]:
                        by[key][classify(c["feedback"])] += 1
    for key in sorted(by):
        tot = sum(by[key].values())
        print(f"\n== {key}: {tot} failed runs out of {calls[key]} tool calls ({tot / max(1, calls[key]):.0%})")
        for cat, n in by[key].most_common():
            print(f"   {cat:<30} {n:4d}  ({n / tot:.0%})")


if __name__ == "__main__":
    main(sys.argv[1:])
