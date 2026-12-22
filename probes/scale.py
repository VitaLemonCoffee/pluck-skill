"""Solver-only scaling probe: Pluck vs ProbLog on hand-written programs of growing size.

Usage: python probes/scale.py {walk,hmm,dice}
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUCK = f"{ROOT}/.venv/bin/pluck"
PROBLOG = f"{ROOT}/.venv/bin/problog"
TMP = tempfile.mkdtemp()


def pluck_run(src, q, tl=30):
    f = f"{TMP}/t.pk"
    open(f, "w").write(src)
    t = time.time()
    try:
        r = subprocess.run([PLUCK, "--json", "--time-limit", str(tl), "--query", q, f],
                           capture_output=True, text=True, timeout=tl + 10)
    except subprocess.TimeoutExpired:
        return round(time.time() - t, 2), "TIMEOUT"
    dt = round(time.time() - t, 2)
    try:
        k = json.loads(r.stdout)[0]["kind"]
        if k.get("result_kind") == "distribution":
            return dt, {g["display"]: round(g["probability"], 5) for g in k["grouped"]}
        return dt, str(k)[:150]
    except Exception:
        return dt, (r.stdout + r.stderr)[:150].replace("\n", " ")


def problog_run(src, tl=30):
    f = f"{TMP}/t.pl"
    open(f, "w").write(src)
    t = time.time()
    try:
        r = subprocess.run([PROBLOG, f], capture_output=True, text=True, timeout=tl)
    except subprocess.TimeoutExpired:
        return tl, "TIMEOUT"
    return round(time.time() - t, 2), (r.stdout.strip() or r.stderr.strip()[-150:]).replace("\n", " ")


def walk_pk(n):
    return f"""
def walk(pos, n):
    if pos == 0 or pos == 6:
        return pos
    if n == 0:
        return pos
    nxt = pos + 1 if Bernoulli(0.5) else pos - 1
    return walk(nxt, n - 1)
query q:
    return walk(3, {n}) == 0
"""


def walk_pl(n):
    return f"""
0.5::up(T) :- between(1,{n},T).
pos(0,3).
pos(T,P2) :- T>0, T1 is T-1, pos(T1,P), P>0, P<6, up(T), P2 is P+1.
pos(T,P2) :- T>0, T1 is T-1, pos(T1,P), P>0, P<6, \\+up(T), P2 is P-1.
pos(T,P) :- T>0, T1 is T-1, pos(T1,P), (P=:=0 ; P=:=6).
ruined :- pos({n},0).
query(ruined).
"""


def hmm_pk(n):
    obs = ", ".join("True" if i % 3 else "False" for i in range(n))
    return f"""
obs = [{obs}]
def chain(prev, k):
    if k == 0:
        return []
    s = Bernoulli(0.7) if prev else Bernoulli(0.2)
    o = Bernoulli(0.9) if s else Bernoulli(0.3)
    return [(s, o), *chain(s, k - 1)]
query q:
    xs = chain(True, {n})
    observe [x[1] for x in xs] == obs
    return xs[{n - 1}][0]
"""


def hmm_pl(n):
    lines = ["0.7::s(T) :- T>0, T1 is T-1, s(T1).", "0.2::s(T) :- T>0, T1 is T-1, \\+s(T1).", "s(0).",
             "0.9::o(T) :- s(T).", "0.3::o(T) :- \\+s(T)."]
    lines += [f"evidence(o({i + 1}),{'true' if i % 3 else 'false'})." for i in range(n)]
    lines.append(f"query(s({n})).")
    return "\n".join(lines)


def dice_pk(n, k):
    return f"""
def roll(n):
    if n == 0:
        return 0
    return Choice(1, 2, 3, 4, 5, 6) + roll(n - 1)
query q:
    return roll({n}) == {k}
"""


def dice_pl(n, k):
    return f"""
1/6::die(I,1); 1/6::die(I,2); 1/6::die(I,3); 1/6::die(I,4); 1/6::die(I,5); 1/6::die(I,6) :- between(1,{n},I).
s(0,0).
s(I,S) :- I>0, I1 is I-1, s(I1,S1), die(I,V), S is S1+V.
q :- s({n},{k}).
query(q).
"""


FAMILIES = {
    "walk": (lambda n: (walk_pk(n), walk_pl(n)), [10, 20, 40, 60]),
    "hmm": (lambda n: (hmm_pk(n), hmm_pl(n)), [10, 20, 40, 80]),
    "dice": (lambda n: (dice_pk(n, int(3.5 * n)), dice_pl(n, int(3.5 * n))), [3, 6, 10, 20, 40]),
}

if __name__ == "__main__":
    make, sizes = FAMILIES[sys.argv[1]]
    for n in sizes:
        pk, pl = make(n)
        print(sys.argv[1], n, "pluck  ", pluck_run(pk, "q"), flush=True)
        print(sys.argv[1], n, "problog", problog_run(pl), flush=True)
