"""Hand-written reference programs (Pluck and ProbLog) for every extension-set family.

Used to (1) validate the Python ground truth against an independent encoding of each problem
and (2) run the solver-only scaling experiment.

Usage: python src/reference.py [--lang pluck|problog|both] [--timeout 60] [--out results/reference.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solvers import run_pluck, run_problog  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def r(x):  # real literal for Pluck
    return repr(float(x))


def B(x):  # bool literal for Pluck
    return "True" if x else "False"


# ------------------------------------------------------------------ Pluck
def pluck_program(it):
    f, p = it["family"], it["params"]
    if f == "dice_sum":
        kind = p["kind"]
        ev = {"atleast": f"total >= {p.get('k')}", "exact": f"total == {p.get('k')}",
              "mult": f"total % {p.get('m')} == 0", "cond": f"total >= {p.get('k')}"}[kind]
        obs = f"    observe first == {p['f']}\n" if kind == "cond" else ""
        return f"""
def roll(n):
    if n == 0:
        return 0
    return Choice(1, 2, 3, 4, 5, 6) + roll(n - 1)

density query answer:
    first = Choice(1, 2, 3, 4, 5, 6)
{obs}    total = first + roll({p['n'] - 1})
    return {ev}
"""
    if f == "exam":
        return f"""
def student():
    studied = Bernoulli({r(p['s'])})
    passed = Bernoulli({r(p['a'])}) if studied else Bernoulli({r(p['b'])})
    return (studied, passed)

density query answer:
    xs = [student() for _ in range({p['n']})]
    observe sum([1 if x[1] else 0 for x in xs]) == {p['m']}
    return sum([1 if x[0] else 0 for x in xs]) >= {p['k']}
"""
    if f == "machine":
        return f"""
def days(w, k):
    if k == 0:
        return []
    s = Bernoulli({r(1 - p['pb'])}) if w else Bernoulli({r(p['pr'])})
    return [s, *days(s, k - 1)]

density query answer:
    xs = [True, *days(True, {p['n']})]
    observe xs[{p['d']}] == {B(not p['obs_broken'])}
    return xs[{p['n']}]
"""
    if f == "weather_hmm":
        return f"""
umb = [{', '.join(B(u) for u in p['umb'])}]

def days(prev, t):
    if t == 0:
        return []
    rain = Bernoulli({r(p['rr'])}) if prev else Bernoulli({r(p['sr'])})
    u = Bernoulli({r(p['ur'])}) if rain else Bernoulli({r(p['us'])})
    return [(rain, u), *days(rain, t - 1)]

density query answer:
    r1 = Bernoulli({r(p['p0'])})
    u1 = Bernoulli({r(p['ur'])}) if r1 else Bernoulli({r(p['us'])})
    xs = [(r1, u1), *days(r1, {p['n'] - 1})]
    observe [x[1] for x in xs] == umb
    return xs[{p['n'] - 1}][0]
"""
    if f == "until_six":
        kind = p["kind"]
        head = f"""
def rolls(t):
    if t == 0:
        return (0, False)
    if Bernoulli({r(p['p'])}):
        return (1, True)
    rest = rolls(t - 1)
    return (1 + rest[0], rest[1])

density query answer:
    res = rolls({p['limit']})
"""
        if kind == "even":
            return head + "    return res[0] % 2 == 0\n"
        if kind == "atleast":
            return head + f"    return res[0] >= {p['k0']}\n"
        return head + f"    observe res[0] >= {p['k0']}\n    return res[1]\n"
    if f == "word":
        kind = p["kind"]
        body = {"ab": "    return has_ab(w)\n",
                "more_a": '    return count(w, "a") > count(w, "b")\n',
                "cond_len": f'    observe last(w) == "c"\n    return len(w) >= {p.get("k")}\n'}[kind]
        return f"""
def letter():
    return ["a", "b", "c"][Categorical([{r(p['pa'])}, {r(p['pb'])}, {r(p['pc'])}])]

def gen(remaining):
    c = letter()
    if remaining == 1:
        return [c]
    if Bernoulli({r(p['stop'])}):
        return [c]
    return [c, *gen(remaining - 1)]

def has_ab(xs):
    match xs:
        case [x, y, *rest]:
            return (x == "a" and y == "b") or has_ab([y, *rest])
        case [x]:
            return False
        case []:
            return False

def count(xs, ch):
    return sum([1 if x == ch else 0 for x in xs])

def last(xs):
    match xs:
        case [x]:
            return x
        case [x, *rest]:
            return last(rest)

density query answer:
    w = gen({p['L']})
""" + body
    if f == "coin_sessions":
        return f"""
heads = [{', '.join(str(x) for x in p['heads'])}]

def session():
    biased = Bernoulli({r(p['f'])})
    x = Binomial(4, {r(p['h'])}) if biased else Binomial(4, 0.5)
    return (biased, x)

density query answer:
    ss = [session() for _ in heads]
    observe [s[1] for s in ss] == heads
    return sum([1 if s[0] else 0 for s in ss]) >= {p['k']}
"""
    if f == "ruin":
        kind = p["kind"]
        ev = {"ruined": "m == 0", "target": f"m == {p['target']}",
              "still": f"m > 0 and m < {p['target']}"}[kind]
        return f"""
def play(m, t):
    if m == 0 or m == {p['target']} or t == 0:
        return m
    nxt = m + 1 if Bernoulli({r(p['w'])}) else m - 1
    return play(nxt, t - 1)

density query answer:
    m = play({p['start']}, {p['n']})
    return {ev}
"""
    raise ValueError(f)


# ------------------------------------------------------------------ ProbLog
def problog_program(it):
    f, p = it["family"], it["params"]
    if f == "dice_sum":
        n, kind = p["n"], p["kind"]
        ev = {"atleast": f"total(S), S >= {p.get('k')}", "exact": f"total({p.get('k')})",
              "mult": f"total(S), S mod {p.get('m')} =:= 0", "cond": f"total(S), S >= {p.get('k')}"}[kind]
        obs = f"evidence(die(1,{p['f']}), true).\n" if kind == "cond" else ""
        return f"""
1/6::die(I,1); 1/6::die(I,2); 1/6::die(I,3); 1/6::die(I,4); 1/6::die(I,5); 1/6::die(I,6) :- between(1,{n},I).
s(0,0).
s(I,S) :- I>0, I1 is I-1, s(I1,S1), die(I,V), S is S1+V.
total(S) :- s({n},S).
{obs}answer :- {ev}.
query(answer).
"""
    if f == "exam":
        n = p["n"]
        return f"""
{p['s']}::studied(I) :- between(1,{n},I).
{p['a']}::passed(I) :- between(1,{n},I), studied(I).
{p['b']}::passed(I) :- between(1,{n},I), \\+studied(I).
sv(I,1) :- studied(I).
sv(I,0) :- \\+studied(I).
pv(I,1) :- passed(I).
pv(I,0) :- \\+passed(I).
cnt(0,0,0).
cnt(I,S,P) :- I>0, I1 is I-1, cnt(I1,S1,P1), sv(I,X), pv(I,Y), S is S1+X, P is P1+Y.
obs :- cnt({n},_,{p['m']}).
evidence(obs, true).
answer :- cnt({n},S,{p['m']}), S >= {p['k']}.
query(answer).
"""
    if f == "machine":
        n = p["n"]
        return f"""
w(0).
{1 - p['pb']:.10g}::stay(T) :- between(1,{n},T).
{p['pr']}::fix(T) :- between(1,{n},T).
w(T) :- T>0, T1 is T-1, w(T1), stay(T).
w(T) :- T>0, T1 is T-1, \\+w(T1), fix(T).
evidence(w({p['d']}), {'false' if p['obs_broken'] else 'true'}).
answer :- w({n}).
query(answer).
"""
    if f == "weather_hmm":
        n = p["n"]
        evs = "\n".join(f"evidence(umb({t + 1}), {'true' if u else 'false'})." for t, u in enumerate(p["umb"]))
        return f"""
{p['p0']}::rain(1).
{p['rr']}::rcont(T) :- between(2,{n},T).
{p['sr']}::rnew(T) :- between(2,{n},T).
rain(T) :- T>1, T1 is T-1, rain(T1), rcont(T).
rain(T) :- T>1, T1 is T-1, \\+rain(T1), rnew(T).
{p['ur']}::umb(T) :- between(1,{n},T), rain(T).
{p['us']}::umb(T) :- between(1,{n},T), \\+rain(T).
{evs}
answer :- rain({n}).
query(answer).
"""
    if f == "until_six":
        L, kind = p["limit"], p["kind"]
        head = f"""
{p['p']:.12g}::six(T) :- between(1,{L},T).
rolls(T,0,no) :- T > {L}.
rolls(T,1,yes) :- T =< {L}, six(T).
rolls(T,N,S) :- T =< {L}, \\+six(T), T1 is T+1, rolls(T1,N1,S), N is N1+1.
"""
        if kind == "even":
            return head + "answer :- rolls(1,N,_), N mod 2 =:= 0.\nquery(answer).\n"
        if kind == "atleast":
            return head + f"answer :- rolls(1,N,_), N >= {p['k0']}.\nquery(answer).\n"
        return head + (f"obs :- rolls(1,N,_), N >= {p['k0']}.\nevidence(obs, true).\n"
                       f"answer :- rolls(1,N,yes), N >= {p['k0']}.\nquery(answer).\n")
    if f == "word":
        L, kind = p["L"], p["kind"]
        head = f"""
{p['pa']}::l(I,a); {p['pb']}::l(I,b); {p['pc']}::l(I,c) :- between(1,{L},I).
{p['stop']}::st(I) :- between(1,{L},I).
alive(1).
alive(I) :- I>1, I1 is I-1, alive(I1), \\+st(I1), I =< {L}.
len(N) :- between(1,{L},N), alive(N), N =:= {L}.
len(N) :- between(1,{L},N), alive(N), N < {L}, st(N).
inc(a,1,0). inc(b,0,1). inc(c,0,0).
cnt(0,0,0).
cnt(I,A,B) :- I>0, I1 is I-1, cnt(I1,A1,B1), l(I,X), inc(X,DA,DB), A is A1+DA, B is B1+DB.
"""
        if kind == "ab":
            return head + "answer :- len(N), between(1,N,I), I < N, l(I,a), I2 is I+1, l(I2,b).\nquery(answer).\n"
        if kind == "more_a":
            return head + "answer :- len(N), cnt(N,A,B), A > B.\nquery(answer).\n"
        return head + (f"obs :- len(N), l(N,c).\nevidence(obs, true).\n"
                       f"answer :- len(N), N >= {p['k']}, l(N,c).\nquery(answer).\n")
    if f == "coin_sessions":
        n = p["n"]
        evs = "\n".join(f"evidence(hc({i + 1},4,{x}), true)." for i, x in enumerate(p["heads"]))
        return f"""
{p['f']}::biased(I) :- between(1,{n},I).
{p['h']}::fh(I,J) :- between(1,{n},I), between(1,4,J), biased(I).
0.5::fh(I,J) :- between(1,{n},I), between(1,4,J), \\+biased(I).
fv(I,J,1) :- fh(I,J).
fv(I,J,0) :- \\+fh(I,J).
hc(I,0,0) :- between(1,{n},I).
hc(I,J,C) :- J>0, J1 is J-1, hc(I,J1,C1), fv(I,J,X), C is C1+X.
bv(I,1) :- biased(I).
bv(I,0) :- \\+biased(I).
bc(0,0).
bc(I,C) :- I>0, I1 is I-1, bc(I1,C1), bv(I,X), C is C1+X.
{evs}
answer :- bc({n},C), C >= {p['k']}.
query(answer).
"""
    if f == "ruin":
        n, T = p["n"], p["target"]
        ev = {"ruined": f"money({n},0)", "target": f"money({n},{T})",
              "still": f"money({n},M), M > 0, M < {T}"}[p["kind"]]
        return f"""
{p['w']}::win(T) :- between(1,{n},T).
money(0,{p['start']}).
money(T,M2) :- T>0, T1 is T-1, money(T1,M), M>0, M<{T}, win(T), M2 is M+1.
money(T,M2) :- T>0, T1 is T-1, money(T1,M), M>0, M<{T}, \\+win(T), M2 is M-1.
money(T,M) :- T>0, T1 is T-1, money(T1,M), (M =:= 0 ; M =:= {T}).
answer :- {ev}.
query(answer).
"""
    raise ValueError(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=["pluck", "problog", "both"])
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--family", default="")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "reference.jsonl"))
    a = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "ext.jsonl"))]
    if a.family:
        items = [it for it in items if it["family"] in a.family.split(",")]
    langs = ["pluck", "problog"] if a.lang == "both" else [a.lang]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)["id"], json.loads(l)["lang"]) for l in open(a.out) if l.strip()}
    with open(a.out, "a") as out:
        for it in items:
            for lang in langs:
                if (it["id"], lang) in done:
                    continue
                prog = (pluck_program if lang == "pluck" else problog_program)(it)
                res = (run_pluck if lang == "pluck" else run_problog)(prog, timeout=a.timeout)
                err = None if res.value is None else abs(res.value - it["answer"])
                rec = {"id": it["id"], "family": it["family"], "level": it["level"], "size": it["size"],
                       "lang": lang, "gold": it["answer"], "value": res.value, "abs_err": err,
                       "secs": res.secs, "timeout": res.timeout,
                       "feedback": None if res.ok else res.feedback[:300]}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                flag = "OK " if err is not None and err < 1e-6 else ("TIMEOUT" if res.timeout else "BAD")
                print(f"{flag} {lang:<8} {it['id']:<20} gold={it['answer']:.6f} got={res.value} {res.secs:6.2f}s"
                      + ("" if res.ok else "  " + res.feedback[:160].replace(chr(10), ' ')), flush=True)


if __name__ == "__main__":
    main()
