"""Generate the BLInD-style extension set (recursive / structured / counting problems).

Ground truth is computed here with plain Python (dynamic programming or exhaustive
enumeration), independently of Pluck and ProbLog.

Usage: python src/gen_ext.py --per-size 6 --out data/ext.jsonl
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from math import comb

SIZES = {
    "dice_sum": [3, 6, 10, 15],
    "exam": [3, 5, 8, 12],
    "machine": [3, 6, 12, 25],
    "weather_hmm": [3, 6, 12, 25],
    "until_six": [4, 8, 15, 30],
    "word": [3, 5, 8, 11],
    "coin_sessions": [2, 4, 8, 12],
    "ruin": [5, 10, 20, 40],
}


def pct(p: float) -> str:
    return f"{round(p * 100)}%"


def rp(rng, lo, hi):
    """A random probability rounded to whole percent."""
    return round(rng.uniform(lo, hi), 2)


def _params(loc):
    """The scalar/list parameters of a generated item (used by reference programs)."""
    skip = {"ctx", "q", "ans", "rng", "dist", "new", "words", "alpha", "post", "lik", "rest"}
    return {k: v for k, v in loc.items() if k not in skip and isinstance(v, (int, float, str, bool, list))}


# ---------------------------------------------------------------- families
def dice_sum(rng, n):
    dist = {0: 1.0}
    for _ in range(n):
        new = {}
        for s, p in dist.items():
            for v in range(1, 7):
                new[s + v] = new.get(s + v, 0) + p / 6
        dist = new
    kind = rng.choice(["atleast", "exact", "mult", "cond"])
    ctx = f"{n} fair six-sided dice are rolled, each independently showing 1 to 6 with equal probability."
    if kind == "atleast":
        k = round(3.5 * n + rng.uniform(-1, 1) * 1.2 * n ** 0.5 * 1.7)
        ans = sum(p for s, p in dist.items() if s >= k)
        q = f"What is the probability that the total of the dice is at least {k}?"
    elif kind == "exact":
        k = round(3.5 * n + rng.choice([-1, 0, 1]) * (n // 3))
        ans = dist.get(k, 0)
        q = f"What is the probability that the total of the dice is exactly {k}?"
    elif kind == "mult":
        m = rng.choice([3, 4, 5])
        ans = sum(p for s, p in dist.items() if s % m == 0)
        q = f"What is the probability that the total of the dice is a multiple of {m}?"
    else:
        f = rng.choice([1, 6])
        k = round(3.5 * n + rng.uniform(-0.5, 1.0) * n ** 0.5 * 1.7)
        rest = {0: 1.0}
        for _ in range(n - 1):
            new = {}
            for s, p in rest.items():
                for v in range(1, 7):
                    new[s + v] = new.get(s + v, 0) + p / 6
            rest = new
        ans = sum(p for s, p in rest.items() if s + f >= k)
        q = f"Given that the first die shows {f}, what is the probability that the total of the dice is at least {k}?"
    return ctx, q, ans, _params(locals())


def exam(rng, n):
    s, a, b = rp(rng, 0.3, 0.8), rp(rng, 0.7, 0.95), rp(rng, 0.1, 0.5)
    # joint distribution of (#studied, #passed)
    dist = {(0, 0): 1.0}
    for _ in range(n):
        new = {}
        for (st, ps), p in dist.items():
            for stud, ps_ in [(1, 1), (1, 0), (0, 1), (0, 0)]:
                pp = (s if stud else 1 - s) * ((a if stud else b) if ps_ else (1 - (a if stud else b)))
                key = (st + stud, ps + ps_)
                new[key] = new.get(key, 0) + p * pp
        dist = new
    m = rng.randint(max(1, n // 3), n - 1) if n > 1 else 1
    k = rng.randint(1, n)
    den = sum(p for (st, ps), p in dist.items() if ps == m)
    num = sum(p for (st, ps), p in dist.items() if ps == m and st >= k)
    ctx = (f"A class has {n} students. Each student independently studied for the exam with probability of {pct(s)}. "
           f"A student who studied passes with probability of {pct(a)}; a student who did not study passes with "
           f"probability of {pct(b)}.")
    q = f"Given that exactly {m} students passed, what is the probability that at least {k} students studied?"
    return ctx, q, num / den, _params(locals())


def machine(rng, n):
    pb, pr = rp(rng, 0.05, 0.4), rp(rng, 0.2, 0.7)
    d = rng.randint(1, max(1, n - 1))
    obs_broken = rng.random() < 0.5
    # forward: P(working at t)
    def step(w):
        return w * (1 - pb) + (1 - w) * pr
    w = 1.0
    for _ in range(d):
        w = step(w)
    w = 0.0 if obs_broken else 1.0
    for _ in range(n - d):
        w = step(w)
    ctx = (f"A machine is working on day 0. Each day, a machine that was working the previous day breaks down "
           f"with probability of {pct(pb)}, and a machine that was broken the previous day is repaired (and works) "
           f"with probability of {pct(pr)}.")
    q = (f"Given that the machine was {'broken' if obs_broken else 'working'} on day {d}, what is the probability "
         f"that it is working on day {n}?")
    return ctx, q, w, _params(locals())


def weather_hmm(rng, n):
    rr, sr = rp(rng, 0.5, 0.8), rp(rng, 0.1, 0.4)  # P(rain | rain yesterday), P(rain | sun yesterday)
    ur, us = rp(rng, 0.6, 0.9), rp(rng, 0.05, 0.3)  # P(umbrella | rain), P(umbrella | sun)
    p0 = rp(rng, 0.3, 0.6)
    umb = [rng.random() < 0.5 for _ in range(n)]
    # forward algorithm (day 1..n), rain on day 1 with prob p0
    alpha = None
    for t in range(n):
        if t == 0:
            pr = [p0, 1 - p0]  # [rain, sun]
        else:
            pr = [alpha[0] * rr + alpha[1] * sr, alpha[0] * (1 - rr) + alpha[1] * (1 - sr)]
        lik = [ur if umb[t] else 1 - ur, us if umb[t] else 1 - us]
        alpha = [pr[0] * lik[0], pr[1] * lik[1]]
        z = sum(alpha)
        alpha = [x / z for x in alpha]
    seq = ", ".join("umbrella" if u else "no umbrella" for u in umb)
    ctx = (f"On day 1 it rains with probability of {pct(p0)}. On each later day, it rains with probability of "
           f"{pct(rr)} if it rained the day before, and with probability of {pct(sr)} if it did not. Each day, "
           f"Bob carries an umbrella with probability of {pct(ur)} if it rains that day and with probability of "
           f"{pct(us)} if it does not. Over days 1 to {n}, Bob was observed with: {seq}.")
    q = f"What is the probability that it rains on day {n}?"
    return ctx, q, alpha[0], _params(locals())


def until_six(rng, limit):
    p = rng.choice([1 / 6, 0.25, 0.3, 0.2])
    die = {1 / 6: "a fair six-sided die and stops as soon as it shows a six",
           0.25: "a loaded die that shows a six with probability of 25% and stops as soon as it shows a six",
           0.3: "a loaded die that shows a six with probability of 30% and stops as soon as it shows a six",
           0.2: "a loaded die that shows a six with probability of 20% and stops as soon as it shows a six"}[p]
    # distribution of number of rolls N (1..limit) and whether a six appeared
    dist = {}
    for k in range(1, limit + 1):
        dist[(k, True)] = (1 - p) ** (k - 1) * p
    dist[(limit, False)] = (1 - p) ** limit
    kind = rng.choice(["even", "atleast", "cond"])
    ctx = f"Ann repeatedly rolls {die}. She gives up after {limit} rolls if no six has appeared."
    if kind == "even":
        ans = sum(v for (k, s), v in dist.items() if k % 2 == 0)
        q = "What is the probability that she rolls the die an even number of times?"
    elif kind == "atleast":
        k0 = rng.randint(2, limit)
        ans = sum(v for (k, s), v in dist.items() if k >= k0)
        q = f"What is the probability that she rolls the die at least {k0} times?"
    else:
        k0 = rng.randint(2, max(2, limit // 2))
        den = sum(v for (k, s), v in dist.items() if k >= k0)
        num = sum(v for (k, s), v in dist.items() if k >= k0 and s)
        ans = num / den
        q = f"Given that she rolled the die at least {k0} times, what is the probability that she eventually rolled a six?"
    return ctx, q, ans, _params(locals())


def word(rng, L):
    pa, pb = rp(rng, 0.2, 0.5), rp(rng, 0.2, 0.4)
    pc = round(1 - pa - pb, 2)
    stop = rp(rng, 0.1, 0.35)
    probs = {"a": pa, "b": pb, "c": pc}
    words = {}
    def rec(w, p):
        for ch in "abc":
            w2, p2 = w + ch, p * probs[ch]
            if len(w2) == L:
                words[w2] = words.get(w2, 0) + p2
            else:
                words[w2] = words.get(w2, 0) + p2 * stop
                rec(w2, p2 * (1 - stop))
    rec("", 1.0)
    kind = rng.choice(["ab", "more_a", "cond_len"])
    ctx = (f"A word is generated one letter at a time. Each letter is 'a' with probability of {pct(pa)}, 'b' with "
           f"probability of {pct(pb)} and 'c' with probability of {pct(pc)}, independently. After each letter, the "
           f"word ends with probability of {pct(stop)}; otherwise another letter is added. A word never has more "
           f"than {L} letters: it always ends after the {L}th letter.")
    if kind == "ab":
        ans = sum(p for w, p in words.items() if "ab" in w)
        q = "What is the probability that the word contains the letter 'a' immediately followed by the letter 'b'?"
    elif kind == "more_a":
        ans = sum(p for w, p in words.items() if w.count("a") > w.count("b"))
        q = "What is the probability that the word contains more 'a's than 'b's?"
    else:
        k = rng.randint(2, max(2, min(L, 4)))
        den = sum(p for w, p in words.items() if w.endswith("c"))
        num = sum(p for w, p in words.items() if w.endswith("c") and len(w) >= k)
        ans = num / den
        q = f"Given that the last letter of the word is 'c', what is the probability that the word has at least {k} letters?"
    return ctx, q, ans, _params(locals())


def coin_sessions(rng, n):
    h, f = rng.choice([0.7, 0.75, 0.8, 0.9]), rp(rng, 0.3, 0.6)
    flips = 4
    biased = [rng.random() < f for _ in range(n)]
    heads = [sum(rng.random() < (h if b else 0.5) for _ in range(flips)) for b in biased]
    post = []
    for x in heads:
        lb = f * comb(flips, x) * h ** x * (1 - h) ** (flips - x)
        lf = (1 - f) * comb(flips, x) * 0.5 ** flips
        post.append(lb / (lb + lf))
    dist = [1.0]
    for p in post:
        new = [0.0] * (len(dist) + 1)
        for c, v in enumerate(dist):
            new[c] += v * (1 - p)
            new[c + 1] += v * p
        dist = new
    k = rng.randint(1, n)
    ans = sum(dist[k:])
    obs = "; ".join(f"session {i + 1}: {x} heads" for i, x in enumerate(heads))
    ctx = (f"A bag contains fair coins and biased coins; a coin drawn from the bag is biased with probability of "
           f"{pct(f)}. A biased coin lands heads with probability of {pct(h)}, a fair coin with probability of 50%. "
           f"In each of {n} sessions, a coin is drawn from the bag (independently, with replacement) and flipped "
           f"{flips} times. The number of heads in each session was: {obs}.")
    q = f"What is the probability that at least {k} of the {n} sessions used a biased coin?"
    return ctx, q, ans, _params(locals())


def ruin(rng, n):
    start, target = rng.choice([(2, 5), (3, 6), (2, 4), (3, 5)])
    w = rp(rng, 0.4, 0.6)
    dist = {start: 1.0}
    for _ in range(n):
        new = {}
        for m, p in dist.items():
            if m in (0, target):
                new[m] = new.get(m, 0) + p
            else:
                new[m + 1] = new.get(m + 1, 0) + p * w
                new[m - 1] = new.get(m - 1, 0) + p * (1 - w)
        dist = new
    kind = rng.choice(["ruined", "target", "still"])
    ctx = (f"A gambler starts with {start} dollars. In each round she bets 1 dollar and wins it with probability of "
           f"{pct(w)} (otherwise she loses it). She stops as soon as she has 0 dollars or {target} dollars, and she "
           f"plays at most {n} rounds.")
    if kind == "ruined":
        ans, q = dist.get(0, 0), "What is the probability that she ends with 0 dollars?"
    elif kind == "target":
        ans, q = dist.get(target, 0), f"What is the probability that she ends with {target} dollars?"
    else:
        ans = sum(p for m, p in dist.items() if m not in (0, target))
        q = f"What is the probability that she is still playing (has neither 0 nor {target} dollars) after {n} rounds?"
    return ctx, q, ans, _params(locals())


FAMILIES = {name: globals()[name] for name in SIZES}


def generate(per_size: int, seed: int = 5585, lo: float = 0.03, hi: float = 0.97):
    rng = random.Random(seed)
    items = []
    for fam, fn in FAMILIES.items():
        for level, size in enumerate(SIZES[fam]):
            made = 0
            while made < per_size:
                ctx, q, ans, params = fn(rng, size)
                if not (lo <= ans <= hi):
                    continue  # keep answers where a 0.01 tolerance is meaningful
                items.append({"id": f"{fam}-L{level}-{made}", "family": fam, "level": level, "size": size,
                              "context": ctx, "query": q, "answer": ans, "params": params})
                made += 1
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-size", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5585)
    ap.add_argument("--out", default="data/ext.jsonl")
    a = ap.parse_args()
    items = generate(a.per_size, a.seed)
    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items to {a.out}")
