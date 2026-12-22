---
name: pluck
description: Answer probability questions exactly by writing a Pluck probabilistic program and running it with the run_pluck tool.
---

# Pluck skill: exact probabilistic inference

Pluck is a probabilistic programming language with Python-like syntax. You describe the random process
step by step, as if simulating it once, and Pluck computes the **exact** probability of what you return,
conditioned on everything you `observe`. Use it for any question of the form "what is the probability
that ... (given that ...)".

## Workflow

1. Read the problem and list the random quantities, their probabilities, and how they depend on each other.
2. Write a program whose final query is **`density query answer:`** and which `return`s a Boolean (the event
   asked about). Pluck then reports `answer: probability = p`, where `p = P(event | observations)`.
3. Call `run_pluck` with the whole program. If it reports an error, fix the program and run it again.
4. Reply with `ANSWER: <p>` as a decimal number (for example `ANSWER: 0.3577`).

## Language essentials

```
x = Bernoulli(0.3)              # True with probability 0.3, else False
c = Choice(1, 2, 3, 4, 5, 6)    # uniform choice among the arguments
k = Categorical([0.2, 0.5, 0.3])# index 0, 1 or 2 with those probabilities
n = Binomial(10, 0.4)           # number of successes in 10 trials
y = Bernoulli(0.9) if x else Bernoulli(0.2)   # conditional probability table
observe x == True               # condition on an observation (query body only)
```

- Statements: assignment, `if/elif/else` (statement or expression), `def`, `return`, `match`, lists,
  list comprehensions, tuples `(a, b)`, `class Name(field1, field2)` records.
- Built-ins: `len`, `sum`, `range`, `min`, `max`, `abs`, `map(f, xs)`, `fold(f, init, xs)`,
  `any(lambda x: ..., xs)`, `all(list_of_bools)`, `zip_with(f, xs, ys)`, `lambda x: ...`.
- `density query answer:` returning a Boolean gives the conditional probability of that Boolean.
  A plain `query name:` reports the whole distribution of what it returns (useful for checking).
- Top-level definitions (`p = 0.3`, `data = [True, False]`, `def f(...)`) may come before the queries.

## Rules that cause most errors

0. **Put every random draw inside the query body** (or inside functions called from it). A top-level
   definition like `rain = Bernoulli(0.2)` is re-drawn *every time* `rain` is used, which silently breaks
   dependencies. Top level is only for constants, data and `def`s.
1. **Each call draws a new random value.** `Bernoulli(0.3)` written twice is two independent coins.
   To use one random variable in several places, store it in a name first (`rain = Bernoulli(0.2)`)
   inside the query.
2. **`observe` only in the body of a query**, never inside a function or a loop. Build a list or value
   first, then observe it: `observe [s[1] for s in steps] == data`.
3. **No mutation.** No `xs.append(...)`, `x += 1`, or `while` loops. Reassigning `x = x + 1` is fine.
   Use recursion or list comprehensions instead of loops.
4. **Whole numbers are naturals.** Negative integer literals (`-1`) are not allowed and `2 - 3` gives `0`.
   Use real numbers with a decimal point (`-1.0`, `0.5`) when values can be negative, and always write
   probabilities as reals (`0.5`, not `1/2`; `1.0 / 6.0` is fine).
5. **Recursion must be bounded.** A process that "repeats until success" must carry a step counter and
   stop after a maximum number of steps; unbounded recursion fails with "recursed too deeply".
6. **Percentages are probabilities:** "with probability of 35%" means `0.35`.
7. **Keep latent variables next to their data** (see "Performance" below): this is the difference
   between a query that takes 0.1 seconds and one that never finishes.

## Performance: the order of random choices matters

Pluck's exact inference is fast when each hidden variable is drawn right next to the observations that
depend on it, and can be **exponentially** slow when all hidden variables are drawn first and all
observations afterwards. Both programs below are correct; only the second scales.

```
# SLOW: all 16 latent `studied` first, then all `passed` -> exceeds time/memory at 16 students
density query answer:
    studied = [Bernoulli(0.3) for _ in range(16)]
    passed = [Bernoulli(0.9) if s else Bernoulli(0.2) for s in studied]
    observe sum(passed) == 4
    return sum(studied) >= 3
```

```
# FAST: one helper call per student draws its latent and its observation together -> 0.1 s
def student():
    studied = Bernoulli(0.3)
    passed = Bernoulli(0.9) if studied else Bernoulli(0.2)
    return (studied, passed)

density query answer:
    xs = [student() for _ in range(16)]
    observe sum([x[1] for x in xs]) == 4
    return sum([x[0] for x in xs]) >= 3
```

The same applies to processes over time: generate each step's hidden state and its observation in the
same recursive call (as in worked example 3), not all states first and all observations after.
If a run reports a time or memory limit, restructure the program this way before anything else.

## Python habits that are errors in Pluck, and what to write instead

| Not allowed in Pluck                           | Write instead                                         |
|------------------------------------------------|-------------------------------------------------------|
| `for i in range(n):` / `while ...:` statements | a list comprehension or a recursive function          |
| `xs.append(x)`, `x += 1`, `xs[i] = v`          | `xs = [*xs, x]`, `x = x + 1`, build a new list        |
| `a, b = f()`                                   | `(a, b) = f()` (parentheses), or `r = f()` then `r[0]`|
| `for i, x in enumerate(xs)` in a comprehension | `for (i, x) in enumerate(xs)` (parentheses)           |
| dicts `{'a': 0.3}`, sets, slices `xs[1:]`      | lists and indices: `xs[Categorical([0.3, 0.7])]`, `match xs: case [x, *rest]:` |
| `x in xs`, `"ab" in s`                         | `any(lambda y: y == x, xs)` or a recursive helper     |
| `def` inside a query or function, docstrings   | `def` only at top level; use `#` comments             |
| `if` / statements at top level                 | put all logic inside `def` or `query` bodies          |

Also allowed: `sum(list_of_bools)` counts the True values, `xs[-1]` is the last element,
`[1, 2] + [3]` concatenates, and strings can be joined with `+`.

## Worked example 1: a small Bayesian network

> Rain occurs with probability 20%. If it rains, the sprinkler is on with probability 1%; otherwise
> with probability 40%. The grass is wet with probability 99% if both are on, 90% if only the sprinkler
> is on, 80% if only it rains, and 0% otherwise. The grass is wet. What is the probability that it rained?

```
density query answer:
    rain = Bernoulli(0.2)
    sprinkler = Bernoulli(0.01) if rain else Bernoulli(0.4)
    if sprinkler and rain:
        wet = Bernoulli(0.99)
    elif sprinkler:
        wet = Bernoulli(0.9)
    elif rain:
        wet = Bernoulli(0.8)
    else:
        wet = False
    observe wet == True
    return rain == True
```

Result: `answer: probability = 0.3577`. Reply `ANSWER: 0.3577`.

## Worked example 2: counting over several variables

> Four coins land heads with probabilities 0.5, 0.6, 0.7 and 0.8. All four are flipped. Given that the
> first coin landed heads, what is the probability that at least three coins landed heads?

```
biases = [0.5, 0.6, 0.7, 0.8]

density query answer:
    flips = [Bernoulli(b) for b in biases]
    observe flips[0] == True
    heads = sum([1 if f else 0 for f in flips])
    return heads >= 3
```

Result: `answer: probability = 0.788`. Reply `ANSWER: 0.788`.

## Worked example 3: a process over time (recursion)

> A lamp is on at minute 0. Each minute, if it is on it switches off with probability 0.3; if it is off
> it switches on with probability 0.6. Someone saw that it was off at minute 2. What is the probability
> that it is on at minute 5?

```
def next_state(on):
    return Bernoulli(0.7) if on else Bernoulli(0.6)

# states(on, n): list of the states at the next n minutes
def states(on, n):
    if n == 0:
        return []
    s = next_state(on)
    return [s, *states(s, n - 1)]

density query answer:
    xs = [True, *states(True, 5)]      # xs[t] = state at minute t
    observe xs[2] == False
    return xs[5] == True
```

Result: `answer: probability = 0.666`. Reply `ANSWER: 0.666`.

## Bounded "repeat until" pattern

```
# Roll a die until a six appears, but at most `limit` times; return the number of rolls.
def rolls_until_six(limit):
    if limit == 0:
        return 0
    if Choice(1, 2, 3, 4, 5, 6) == 6:
        return 1
    return 1 + rolls_until_six(limit - 1)
```

## Checklist before running

- The final query is named `answer`, is a `density query`, and returns a Boolean.
- Every random variable used more than once is stored in a name.
- Every observation in the problem appears as an `observe` in the query body.
- Probabilities are reals between 0.0 and 1.0.
