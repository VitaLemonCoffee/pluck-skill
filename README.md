# Pluck as an LLM skill for exact probabilistic inference

Language models are unreliable at multi-step probability calculations. A common fix is to let the
model write a program for an exact solver, usually [ProbLog](https://dtai.cs.kuleuven.be/problog/) [2].
This project tests whether **Pluck** [3], a probabilistic language with Python-like syntax, recursion and
lists, is a better target for a *local* model. Each language is packaged as a **skill**: a guide plus
a tool that runs programs and returns the result or the error message.

This repository has the code, both skills, the new dataset, and the full traces of every run.

## An example problem

This is `blind-85`, a two-variable question from the BLInD dataset [1]:

> If n1 is False, then n0 is True with probability of 12%. If n1 is False, then n0 is False with
> probability of 88%. If n1 is True, then n0 is True with probability of 13%. If n1 is True, then n0 is
> False with probability of 87%. n1 is true with probability of 63%. n1 is false with probability of 37%.
>
> **What is the probability that n1 is False given that n0 is True?**

The correct answer is **0.3515**. Below is what Qwen3.5-35B wrote with each skill (its comments
removed; the one comment shown is ours).

With the Pluck skill it answers 0.3515, which is correct:

```python
density query answer:
    n1 = Bernoulli(0.63)
    n0 = Bernoulli(0.12) if not n1 else Bernoulli(0.13)
    observe n0 == True
    return n1 == False
```

With the ProbLog skill it answers 0.3335, which is wrong, and **no error is raised**:

```prolog
0.63::n1.
0.12::n0 :- \+n1.
0.88::\+n0 :- \+n1.    % a second, independent event, not "the other 88%"
0.13::n0 :- n1.
0.87::\+n0 :- n1.
evidence(n0, true).
answer :- \+n1.
query(answer).
```

The two "False" sentences should not become clauses at all. This kind of mistake accounts for much of
the gap between the two languages on BLInD.

BLInD networks have a fixed set of variables, so we also wrote an **extension set** of problems with
recursion and repeated structure. For example, `ruin-L0-1` (answer: 0.375):

> A gambler starts with 2 dollars. In each round she bets 1 dollar and wins it with probability of 50%
> (otherwise she loses it). She stops as soon as she has 0 dollars or 4 dollars, and she plays at most
> 5 rounds. **What is the probability that she ends with 4 dollars?**

## Main results

Share of questions answered within 0.01 of the true probability:

| Model | Set | Pluck skill | ProbLog skill | ProbLog skill v2 † | No tool ‡ | Pluck tool, no skill ‡ |
|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B | BLInD (90)      | **98%** | 68% | 83% | 71% | 71% |
| Qwen3.5-35B-A3B | extension (128) | **93%** | 62% | 62% | 73% | 62% |
| Qwen3.5-9B      | BLInD (90)      | **89%** | 38% | 60% | 58% | not run |
| Qwen3.5-9B      | extension (128) | **79%** | 44% | 41% | 41% | not run |

† Written *after* seeing test results, to check whether clearer wording fixes the mistake shown above.
Treat it as a post-hoc check. ‡ Run on a subset: 45 BLInD and 64 extension questions.

**Pluck is more accurate than ProbLog for both models on both sets** (paired McNemar test,
p < 0.0001 in all four cases). Its accuracy also holds up better as BLInD networks grow:

![BLInD accuracy by network size](figures/blind_by_depth.png)

**On the extension set, the gap is largest where state must be carried along** (`ruin`,
`coin_sessions`). ProbLog keeps up best on simple chains such as `weather_hmm`, where it beats Pluck
for the 9B model:

![Extension set accuracy by family](figures/ext_by_family.png)

**Pluck is also the fastest condition**, at 21–27 s per question against 41–84 s for ProbLog:

![Mean seconds per question](figures/latency.png)

**The skill is essential.** Given the Pluck tool without the guide, the 35B model never wrote a
program that ran (0 of 570 attempts). Its correct answers there came from its own reasoning.

Two more figures are in `figures/`: accuracy by problem size (`ext_by_level.png`) and solver speed on
hand-written programs (`solver_scaling.png`).

**Limitations.** There is one run per question, at temperature 0.6. BLInD is subsampled (90 of 900).
We designed the extension set with Pluck's strengths in mind, and the same author wrote both skills.
We did not test a condition where the model can write and run Python.

## Replicating

### 1. Set up

The original runs used Linux (WSL2), Python 3.14.2, Ollama 0.40.25 and one 16 GB GPU, with the 35B
model partly offloaded to the CPU.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install /path/to/pluck_student-0.1.0-py3-none-manylinux2014_x86_64.whl

git clone https://github.com/HLR/BLInD.git external/BLInD
git -C external/BLInD checkout c79a7ca54c23864d20022736af3a85383db35c76

ollama pull qwen3.5:35b-a3b
ollama pull qwen3.5:9b
```

* **Pluck** is the student release 0.1.0. It was provided as course material, so it is not included
  here and you need your own copy of the wheel
  (SHA-256 `f497d929f4770759411137b086381cff190319b974c821ced5aa726cf77de1d5`). You can redo the analysis
  in step 2 without it.
* **The environment must be at `.venv/`** in the repository root, because the solver runners look there.
* **Models** are 4-bit (Q4_K_M). Ollama digests: `72aac7c28be8` (35B) and `56671c2ab938` (9B).
* **Ollama address**: `http://localhost:11434` by default; set `OLLAMA_HOST` (with `http://`) to change it.

### 2. Recompute the tables and figures from our data

This needs no GPU, Pluck or BLInD:

```bash
.venv/bin/python src/analyze.py results/*__*.jsonl              # accuracy, tokens, latency
.venv/bin/python src/errors.py results/*__*.jsonl               # classes of failed program runs
.venv/bin/python src/figures.py                                 # all figures

# paired McNemar test between two conditions
A=results/blind__pluck__qwen3.5_35b-a3b__think-true.jsonl
B=results/blind__problog__qwen3.5_35b-a3b__think-true.jsonl
.venv/bin/python src/analyze.py $A --pair $A $B
```

### 3. Rerun the experiments

**Move our results away first.** Every script skips questions that already have a result, so with our
data in place nothing would run.

```bash
mv results results_original && mkdir results
```

Try one condition on a few questions:

```bash
.venv/bin/python src/run.py --model qwen3.5:9b --method pluck --dataset blind --per-group 1
```

Then run the full grid, which took about 33 hours in total. Start each script after the previous one
finishes. If one is interrupted, run it again and it will resume.

```bash
./run_all.sh          # main grid: pluck, problog, direct, pluck_noskill
./after_main.sh       # retries infrastructure errors, then runs problog_v2
./sensitivity.sh      # reruns replies that hit the 8,192-token cap, with a 16,384 cap
.venv/bin/python src/reference.py --lang both --timeout 60    # solver-only timing, no LLM
```

In our run, `pluck_noskill` was moved to the end of the queue (`noskill_last.sh`) because it is slow.
`run_all.sh` already includes it. Expect small differences from our numbers: sampling uses a fixed
seed, but GPU inference is not fully deterministic.

## Experiment details

| Method | The model gets |
|---|---|
| `pluck`         | `skills/pluck/SKILL.md` and a `run_pluck` tool |
| `problog`       | `skills/problog/SKILL.md` and a `run_problog` tool |
| `problog_v2`    | the ProbLog skill with the conditional-probability rule rewritten (post hoc) |
| `direct`        | no tool; it reasons to a number |
| `pluck_noskill` | the `run_pluck` tool and a short description of Pluck |

* **Episode:** up to 6 program runs and 9 model turns. The model ends with `ANSWER: <p>`; if it never
  does, the last successful solver value is used.
* **Model settings:** thinking on, temperature 0.6, top-p 0.95, top-k 20, seed 0, 32K context, at most
  8,192 output tokens per reply (`NUM_PREDICT`).
* **Solver limits:** 30 s and 4 GB of memory per program.
* **Scoring:** correct if |answer − truth| ≤ 0.01, as in BLInD.
* **BLInD sample:** 10 questions for each network size from 2 to 10, chosen with a fixed seed.
* **Extension set** (`data/ext.jsonl`): 8 families × 4 sizes × 6 questions, of which 4 per size are
  used for testing. `src/gen_ext.py` regenerates the file exactly. True answers are computed in Python
  and checked against hand-written Pluck and ProbLog programs in `src/reference.py`.
* **Dev/test split:** the two main skills were tuned only on dev questions (`--split dev`) and then
  frozen. `problog_v2` is the exception.

## Repository layout

```
skills/              the skills given to the models
skills_frozen/       copies of the two main skills, frozen before the test runs
data/ext.jsonl       the extension set
src/run.py           runs one condition (model x method x dataset)
src/agent.py         prompts and the agent loop over Ollama
src/solvers.py       runs Pluck and ProbLog programs with time and memory limits
src/gen_ext.py       generates the extension set
src/reference.py     hand-written programs for every extension family
src/analyze.py, errors.py, figures.py, cap_ids.py    analysis
results/             one JSON line per question, with reasoning, programs and errors
results/sens16k/     reruns with the 16,384-token cap
results/smoke*/      early tests on dev questions
probes/              small programs used to explore Pluck and ProbLog
logs/frozen_versions.txt    file hashes and changes made during the runs
EXPERIMENT_PLAN.md   the plan, and changes made during the runs
```

Local directory paths inside solver error messages in `results/` were replaced with `<project>`.
Nothing else in the traces was edited.

## Related work

The closest earlier work, and how this project differs:

* **BLInD** [1] is the benchmark we use. Its authors had LLMs write Python, Monte Carlo and ProbLog
  programs. ProbLog worked best, with 62% for GPT-3.5, 89% for Llama 3 70B and 98% for GPT-4. This is
  higher than our ProbLog results. Their models are different, and their prompt has three examples in
  the BLInD format, while our skills are general guides to a language. Our results therefore compare
  two general guides; they do not show the best that ProbLog can do on BLInD.
* **QUITE** [4] has more varied, real-world questions. Its authors fine-tuned a 7B model to translate
  text into ProbLog. We do no fine-tuning.
* **RefineStat** [5] helps small models write PyMC programs for statistical modelling, by constraining
  what the model can generate. It also reports programs that run but mean the wrong thing. We change only
  the prompt and the tool, and our questions have exact answers.
* **Pluck** [3] and **ProbLog** [2] are the two languages we compare. The Pluck paper evaluates the
  speed of the solver, not programs written by LLMs.

## References

[1] A. Nafar, K. B. Venable, P. Kordjamshidi. *Reasoning over Uncertain Text by Generative Large
Language Models.* AAAI 2025. [doi:10.1609/aaai.v39i23.34674](https://doi.org/10.1609/aaai.v39i23.34674),
[github.com/HLR/BLInD](https://github.com/HLR/BLInD)

[2] D. Fierens, G. Van den Broeck, J. Renkens, D. Shterionov, B. Gutmann, I. Thon, G. Janssens,
L. De Raedt. *Inference and Learning in Probabilistic Logic Programs Using Weighted Boolean Formulas.*
Theory and Practice of Logic Programming 15(3), 2015.
[doi:10.1017/S1471068414000076](https://doi.org/10.1017/S1471068414000076)

[3] M. Bowers, A. K. Lew, J. B. Tenenbaum, A. Solar-Lezama, V. K. Mansinghka. *Stochastic Lazy
Knowledge Compilation for Inference in Discrete Probabilistic Programs.* PLDI 2025.
[doi:10.1145/3729325](https://doi.org/10.1145/3729325)

[4] T. P. Schrader, L. Lange, S. Razniewski, A. Friedrich. *QUITE: Quantifying Uncertainty in Natural
Language Text in Bayesian Reasoning Scenarios.* EMNLP 2024.
[doi:10.18653/v1/2024.emnlp-main.153](https://doi.org/10.18653/v1/2024.emnlp-main.153)

[5] M. Kanda, S. Ugare, S. Misailovic. *RefineStat: Efficient Exploration for Probabilistic Program
Synthesis.* ICLR 2026. [arXiv:2509.01082](https://arxiv.org/abs/2509.01082)
