# Experiment plan (as of 2026-12-21 03:30 EST)

## Question
Does a Pluck skill (guide + `run_pluck` tool with error feedback) let a local LLM answer probability
questions in text more accurately / faster than a matched ProbLog skill, or than answering directly?
Where does it help (BLInD Bayesian networks vs recursive / structured / counting problems)?

## Conditions
| method          | what the model gets                                             |
|-----------------|-----------------------------------------------------------------|
| `pluck`         | Pluck skill + `run_pluck`, up to 6 runs with error feedback       |
| `problog`       | matched ProbLog skill + `run_problog`, same budget                |
| `direct`        | no tool, thinking on, must state `ANSWER:`                        |
| `pluck_noskill` | `run_pluck` + one-paragraph description only (ablation: does the skill matter?) |

Models: `qwen3.5:35b-a3b` (main) and `qwen3.5:9b` (small). Thinking on, temperature 0.6, seed 0.
Score: |answer - gold| <= 0.01 (BLInD's criterion). Paired McNemar tests between methods.

## Data (test split; smoke tests and skill tuning used only the disjoint dev split)
* BLInD: 10 per depth x 9 depths (2..10) = **90**
* Extension set: 4 per (family, size) x 8 families x 4 sizes = **128**
  (ground truth = Python DP, verified exactly against hand-written Pluck and ProbLog programs)
* "Subset" for the expensive conditions: BLInD 5/depth (45) + extension 2/group (64) = **109**

## Grid, priority order, and estimated compute
| # | model | method        | items | est. s/item | est. hours |
|---|-------|---------------|-------|-------------|------------|
| 1 | 35B   | pluck         | 218   | ~45         | 2.7        |
| 2 | 35B   | problog       | 218   | ~80         | 4.8        |
| 3 | 9B    | pluck         | 218   | ~35         | 2.1        |
| 4 | 9B    | problog       | 218   | ~65         | 3.9        |
| 5 | 35B   | direct        | 109   | ~200        | 6.0        |
| 6 | 9B    | direct        | 109   | ~150        | 4.5        |
| 7 | 35B   | pluck_noskill | 109   | ~60         | 1.8        |
|   |       |               |       | **total**   | **~26 h**  |

Estimates come from smoke test v1 (9B) and measured token rates; they will be updated from the first
hour of each run. Runs execute in priority order, so the core Pluck-vs-ProbLog comparison on the main
model finishes first (~7.5 h) even if later runs are cut.

## Already done
* Solver-only scaling (`results/reference.jsonl`): 192 items x 2 languages, 0 wrong values.
  Pluck <= 0.5 s everywhere; ProbLog times out (60 s) on dice sums >= 10 dice and on the 12-student
  `exam` family, and ties on chains (machine, HMM, random walk, word, until-six).
* Smoke v1 (9B, dev items, old skill): BLInD Pluck 3/3, ProbLog 2/3; extension Pluck 14/16,
  ProbLog 7/16. Errors used to revise *both* skills (Python-isms table for Pluck, error-message table
  for ProbLog, performance/variable-order sections for both).

## Deliverables
* `results/*.jsonl` (full traces), `src/analyze.py` tables, figures (accuracy by depth/size,
  latency, tool-error types), and a short write-up of findings and Pluck pitfalls.

## Added during the run (2026-12-21 ~06:00)
* **`problog_v2`** (both models, full test set; queued in `after_main.sh` after the main grid).
  Motivation: on BLInD, 35B+ProbLog scored 68% vs 98% for Pluck, mostly from programs that *run* but
  encode the "false" rows of a CPT as separate probabilistic clauses (negated heads such as
  `0.88::\+n0 :- \+n1.`, or independent `n0_true` / `n0_false` atoms). ProbLog accepts these silently.
  The original ProbLog skill's rule 2 ended with "(use `\+` for the false cases)", which can be read as
  inviting negated heads. `skills/problog_v2/SKILL.md` rewrites that rule unambiguously and warns
  against false-case clauses. This is a post-hoc check on my own skill wording, reported as such;
  the original `problog` results are kept unchanged.
* `repair.sh`: re-runs items whose record has an infrastructure error (one Ollama HTTP 500 so far).

## Added on 2026-12-21 evening / 2026-12-22
* **Output-token cap check** (`sensitivity.sh`). Each model reply was capped at 8,192 output tokens,
  and thinking counts toward the cap; the 32K context window was never close to full. The items
  where any turn hit the cap (pluck and problog, both models: 64 items) are re-run with
  `NUM_PREDICT=16384` into `results/sens16k/`. Main-grid results are unchanged.
  `agent.py` reads `NUM_PREDICT` (default 8192), and `run.py --ids` restricts a run to listed items.
* **`pluck_noskill` moved to the end of the queue** (`noskill_last.sh`): it took about 230 s per item
  (every item used all 6 runs), which would have delayed problog_v2 by about 7 hours.
  It runs after the output-cap check and can be cut short; BLInD runs first.
* problog_v2 dropped from the output-cap check to save time.

## Status: complete (2026-12-22 11:04 EST)
All conditions finished: main grid (pluck/problog × 2 models × BLInD 90 + extension 128), direct and
pluck_noskill subsets, repair pass, problog_v2 for both models, 16K output-cap check. Results are in `results/`,
figures in `figures/`, and a summary in `README.md`.
