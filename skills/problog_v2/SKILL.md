---
name: problog_v2
description: Answer probability questions exactly by writing a ProbLog program and running it with the run_problog tool.
---

# ProbLog skill: exact probabilistic inference

ProbLog is probabilistic logic programming: Prolog clauses annotated with probabilities. You state the
probabilistic facts and the rules that connect them, add the observations as `evidence`, and ProbLog
computes the **exact** probability of each `query`, conditioned on the evidence. Use it for any question
of the form "what is the probability that ... (given that ...)".

## Workflow

1. Read the problem and list the random quantities, their probabilities, and how they depend on each other.
2. Write a program that defines an atom **`answer`** that is true exactly when the event asked about holds,
   and ends with **`query(answer).`** ProbLog then reports `answer: probability = p`, where
   `p = P(answer | evidence)`.
3. Call `run_problog` with the whole program. If it reports an error, fix the program and run it again.
4. Reply with `ANSWER: <p>` as a decimal number (for example `ANSWER: 0.3577`).

## Language essentials

```
0.3::x.                                  % x is true with probability 0.3
1/6::die(1); 1/6::die(2); 1/6::die(3); 1/6::die(4); 1/6::die(5); 1/6::die(6).  % one choice among several
0.9::y :- x.                             % if x, y is true with probability 0.9
0.2::y :- \+x.                           % if not x, y is true with probability 0.2
evidence(x, true).                       % condition on an observation
answer :- y.                             % the event asked about
query(answer).
```

- Rules: `head :- body.` with `,` for and, `;` for or, `\+` for not. Facts end with a period.
- Arithmetic: `X is Y + 1`, comparisons `X > 3`, `X =:= Y`, `X =\= Y`; `between(1, 5, I)` enumerates integers.
- Parameterised facts: `0.5::heads(I) :- between(1, 4, I).` gives one **independent** coin per `I`.
- Annotated disjunctions `p1::a; p2::b.` choose at most one of the atoms (exactly one if the p's sum to 1).
- `evidence(atom, true)` / `evidence(atom, false)` conditions on the atom's truth value.

## Rules that cause most errors

1. **A ground fact is one random variable.** `rain` used in several rules is the same rain everywhere.
   To get independent draws (several dice, one coin per day), give the fact an argument: `die(I, V)`.
2. **A conditional probability table needs one clause per parent combination**, each giving the
   probability that the child is **true**, and every parent combination must appear (use `\+parent`
   in the *body* for a parent that is false). **Never write a clause for the child being false**:
   no negated heads like `0.88::\+wet :- rain.` and no separate `wet_false` atoms. ProbLog accepts
   such programs without an error but computes wrong probabilities; P(false) = 1 - P(true) is implied.
   If the text says "If rain is True, wet is True with 80% and False with 20%", write only
   `0.8::wet :- rain.`
3. **Atoms are lowercase; variables start with an uppercase letter.** `Rain` is a variable, not an atom.
4. **Every atom used must be defined**; an undefined atom is an error, not "false".
5. **Recursion must terminate**: count steps with an integer argument that decreases (or increases up
   to a limit) and guard it with a comparison such as `T > 0`.
6. **Percentages are probabilities:** "with probability of 35%" means `0.35`.
7. **Counting** needs a recursive predicate that carries the running count (see example 2).

## Performance: how the program is written matters

ProbLog grounds the program and compiles it into a formula; the cost depends on how many ground atoms
and proofs the rules create, and can grow **exponentially** with a careless encoding.

- Carry running counts or sums in a recursive predicate (`count(I, C)` in worked example 2), so that
  sub-results are shared; do not enumerate every combination of outcomes explicitly.
- Bound every recursion and every parameterised fact with `between(1, N, I)` so grounding is finite
  and small; do not create facts for indices the problem never uses.
- Keep the arguments of recursive predicates to what is needed (time step, running count); extra
  arguments multiply the number of ground atoms.
- Put each `evidence(...)` on a single ground atom.

If a run reports a time or memory limit, restructure the program this way before anything else.

## Common error messages and how to fix them

| Error                                              | Cause and fix                                                     |
|----------------------------------------------------|-------------------------------------------------------------------|
| `UnknownClause: No clauses found for 'p/N'`        | `p` with N arguments is used but never defined (check the name and the number of arguments). |
| `NonGroundProbabilisticClause`                     | a probabilistic fact/rule has a variable its body does not bind: add `between(1, N, I)` to the body. |
| `CallModeError ... is/2` or `>/2`                  | arithmetic on an unbound variable: order the body so every variable gets a value (e.g. from `between` or an earlier goal) before `is` or a comparison. |
| `AccessError: Can not overwrite built-in`          | do not define predicates named `true`, `false`, `is`, `between`, `length`, ... |
| `UnexpectedCharacter` / `ParseError`               | Python syntax (`{}`, `=` assignment, `for`, `if`) does not exist; every clause ends with `.`; comments start with `%`. |
| no results printed                                 | the program has no `query(answer).` line.                         |
| `NegativeCycle: Negative cycle detected`           | a predicate depends on its own negation (e.g. `on(T) :- \+on(T)`): make the recursion go through an earlier step `T1 is T - 1`, as in example 3. |
| `between/3` / `is/2` gets `40-1-1-...` or `T-1`    | arithmetic is **not** evaluated inside arguments: write `T1 is T - 1, p(T1)`, never `p(T-1)`. |
| `UnknownClause ... '0.7/0'`, `'\+evidence(...)'`   | probabilities go only at the start of a fact/rule head (`0.7::a(T) :- b(T).`), never inside a body; `evidence(atom, false)` (not `\+evidence`) states a false observation. |

Also: `/` is real division (`7 / 2 = 3.5`), `//` is integer division, `mod` is remainder; `\+ goal`
needs `goal`'s variables to be bound; a rule may have several clauses, which act as "or".

## Worked example 1: a small Bayesian network

> Rain occurs with probability 20%. If it rains, the sprinkler is on with probability 1%; otherwise
> with probability 40%. The grass is wet with probability 99% if both are on, 90% if only the sprinkler
> is on, 80% if only it rains, and 0% otherwise. The grass is wet. What is the probability that it rained?

```
0.2::rain.
0.01::sprinkler :- rain.
0.4::sprinkler :- \+rain.
0.99::wet :- sprinkler, rain.
0.9::wet :- sprinkler, \+rain.
0.8::wet :- \+sprinkler, rain.
evidence(wet, true).
answer :- rain.
query(answer).
```

Result: `answer: probability = 0.3577`. Reply `ANSWER: 0.3577`.

## Worked example 2: counting over several variables

> Four coins land heads with probabilities 0.5, 0.6, 0.7 and 0.8. All four are flipped. Given that the
> first coin landed heads, what is the probability that at least three coins landed heads?

```
0.5::heads(1). 0.6::heads(2). 0.7::heads(3). 0.8::heads(4).

% count(I, C): C of the coins 1..I landed heads
count(0, 0).
count(I, C) :- I > 0, I1 is I - 1, count(I1, C1), heads(I), C is C1 + 1.
count(I, C) :- I > 0, I1 is I - 1, count(I1, C), \+heads(I).

evidence(heads(1), true).
answer :- count(4, C), C >= 3.
query(answer).
```

Result: `answer: probability = 0.788`. Reply `ANSWER: 0.788`.

## Worked example 3: a process over time (recursion)

> A lamp is on at minute 0. Each minute, if it is on it switches off with probability 0.3; if it is off
> it switches on with probability 0.6. Someone saw that it was off at minute 2. What is the probability
> that it is on at minute 5?

```
on(0).
0.7::stay_on(T) :- between(1, 5, T).
0.6::turn_on(T) :- between(1, 5, T).
on(T) :- T > 0, T1 is T - 1, on(T1), stay_on(T).
on(T) :- T > 0, T1 is T - 1, \+on(T1), turn_on(T).

evidence(on(2), false).
answer :- on(5).
query(answer).
```

Result: `answer: probability = 0.666`. Reply `ANSWER: 0.666`.

## Bounded "repeat until" pattern

```
% Roll a die until a six appears, but at most Limit times; rolls(T, N): starting at roll T, N rolls are made.
1/6::six(T) :- between(1, 20, T).
rolls(T, Limit, 0) :- T > Limit.
rolls(T, Limit, 1) :- T =< Limit, six(T).
rolls(T, Limit, N) :- T =< Limit, \+six(T), T1 is T + 1, rolls(T1, Limit, N1), N is N1 + 1.
```

## Checklist before running

- There is a rule for `answer` and the program ends with `query(answer).`
- Independent random events have distinct (parameterised) facts; shared ones use the same fact.
- Every observation in the problem appears as an `evidence(...)` line.
- Probabilities are numbers between 0.0 and 1.0.
