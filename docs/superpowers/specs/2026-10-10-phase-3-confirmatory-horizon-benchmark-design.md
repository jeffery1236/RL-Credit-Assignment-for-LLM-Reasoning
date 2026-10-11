# Phase 3 Confirmatory and Horizon Benchmark Design

**Date:** 2026-10-10

**Status:** Predeclared. Written and committed before any new problem was
scored or any new rollout was drawn.

## Why this exists

Benchmark B (the stratified capability benchmark) returned `NOT-DEMONSTRATED`
under its predeclared design. A post-hoc check on the same saved rollouts then
used one parent rollout pool per state instead of one per action, and K=16
beat Uniform on every bootstrap replicate. That check was chosen after seeing
the data, so it cannot confirm itself. This design tests it on problems no
earlier benchmark has seen, then asks whether the finding survives longer
reasoning horizons.

Benchmarks A and B and their decisions are not changed or rerun.

## Key terms

- **Shared parent pool:** one set of 16 rollouts from the state *before* any
  move, reused as the baseline for every move at that state.
- **Child pool:** 16 rollouts from the state *after* one move.
- **Uniform Outcome Credit:** the first child outcome, no baseline.
- **Sampled Counterfactual Advantage at K:** mean of the first K child
  outcomes minus mean of the first K shared-parent outcomes.
- **Child average at K=16:** mean of the first 16 child outcomes, no baseline.
  It exists only to isolate what the baseline adds.
- **Within-state rank fidelity:** Benchmark B's metric. Exact and estimated
  credits are ranked inside each state, then the ranks are pooled and
  rank-correlated.
- **Cross-state rank fidelity:** estimated credit is rank-correlated with the
  exact advantage across all selected state-action pairs at once, without
  per-state ranking.

## A property the primary metric cannot see

With a shared parent pool, the baseline is the same number for every move at a
state. Subtracting a constant cannot reorder moves, so under within-state rank
fidelity, Sampled Counterfactual Advantage at K ranks moves exactly like the
child average at K. The primary gate below therefore measures whether averaging
16 child rollouts ranks moves better than one rollout. It does not measure the
baseline's contribution.

The baseline matters when credits are compared across states, which is what a
policy-gradient update does across trajectories. The predeclared secondary
gates use cross-state rank fidelity for that reason.

## Benchmark C: confirmatory capability (four numbers)

### Problems

`data/v1/validation.jsonl`, rows with `n_values == 4`, sorted by
`canonical_hash`, taking positions `50` through `99`. Positions `0` through `49`
are exactly the Benchmark A/B problems, so these 50 are the next unused rows.
The test split stays untouched.

### State selection

Unchanged from Benchmark B except for depth: for each problem and each depth in
`{0, 1}`, select the eligible state (at least three legal actions) with the
widest exact-advantage spread, ties broken by higher on-policy occupancy and
then canonical state order, and score every legal action there. Depth `2` is
excluded because one merge remains there, so every estimator recovers the exact
ranking and the depth separates nothing.

### Rollouts

For each selected state, draw one shared parent pool of 16 outcomes. For each
action, draw one child pool of 16 outcomes. Each pool uses one RNG stream
seeded from its identity. Rollout seed `20261010`; bootstrap seed `20261011`.
Raw outcomes are persisted; estimators are derived, never stored.

The policy is the same menu-order-averaged Qwen3.5-4B constrained policy as
Benchmarks A and B: five menu orderings, temperature `1.0`, the same prompt
version and rules, pinned model and tokenizer revisions.

### Primary gate

Bootstrap 1,000 paired replicates. Each replicate resamples problems as
clusters, resamples the shared parent pool once per state and each child pool
once per action, then derives every estimator from that one draw.

Benchmark C returns `CONFIRMED` only when, on within-state rank fidelity:

- the median of paired per-replicate `(K=16 - Uniform)` differences is at
  least `0.10`; and
- K=16 beats Uniform in at least `80%` of replicates.

Otherwise it returns `NOT-CONFIRMED`.

### Secondary gates (predeclared, reported beside the primary)

Same bootstrap replicates, same thresholds, on cross-state rank fidelity:

1. **Baseline value:** K=16 versus child average at K=16. This is the only
   comparison here that isolates the shared baseline.
2. **Cross-state capability:** K=16 versus Uniform.

These never override the primary decision.

### Descriptive metrics (no gate)

Fidelity by K and by depth, pivotal-action detection, sign agreement on
selected actions with nonzero exact advantage, and fidelity versus rollouts
spent per decision.

## Horizon study (five and six numbers)

### Depths

Selection uses depths `0` through `n_values - 3`: `{0, 1, 2}` for five
numbers and `{0, 1, 2, 3}` for six numbers. The last-decision depth is
excluded for the same reason as in Benchmark C.

### Model-free feasibility profile

Before any paid run, profile every five- and six-number validation problem
with the exact oracle only: DAG nodes, nonterminal states, oracle time, and
eligible states per depth. Project scoring time from the measured `5.88`
state-scorings per second, times five menu orderings.

A number-count stratum stops if more than `5%` of its problems exceed the
existing `100,000`-node exact-DAG limit. No sampled oracle is substituted.

### Five numbers

`n_values == 5`, sorted by `canonical_hash`, nested prefixes:

1. **Canary:** the first 5 problems.
2. **Wedge:** the first 20, if the canary completed with valid checkpoints and
   measured throughput within 2× of projection.
3. **Pilot:** the first 50, if the projected cost of the remaining problems is
   at most `$10`.

Expansion depends only on those operational criteria, never on estimator
outcomes. The same primary and secondary statistics as Benchmark C are
reported. The gate decision is labelled confirmatory only at 50 problems; at 5
or 20 it is reported as exploratory.

### Six numbers

A feasibility canary, not an estimator conclusion: the single six-number
validation problem with the fewest nonterminal states among those with an
eligible state at every depth in `{0, 1, 2, 3}`. It runs only if its projected
scoring time is at most six hours and projected cost at most `$5`. Otherwise
the study stops after the model-free profile and records why.

## Compute and safety

- Cumulative Phase 3 ceiling: `$50`. About `$0.32` was spent on Benchmarks A
  and B.
- Every launch: pinned image digest, network volume for resumable per-problem
  checkpoints, scoring batch size `1`, six-hour Pod cutoff, preflight refusal
  above the per-run ceiling.
- Downloads go to an isolated staging directory; only the run's own subtree is
  promoted. Benchmark A's manifest is verified unchanged after promotion.

## Artifacts

New root `artifacts/phase3/credit-estimator-confirmatory/qwen3.5-4b/`, one
subdirectory per run: `four-number/`, `five-number/`, `six-number-canary/`,
plus `horizon_feasibility.json`. Each run directory holds a run manifest,
per-problem checkpoints, a canonical aggregate, a Markdown report, and SVG
plots. Large checkpoints may move to a release archive as Benchmark A's did.

## Decision rule for Phase 4

Recommend moving to Phase 4 (the RL baseline) only if Benchmark C is
`CONFIRMED` and the five-number study shows nonzero credit structure at an
affordable exact-policy cost. A `CONFIRMED` primary with a failed baseline-value
gate means extra child rollouts help but the baseline adds nothing measurable;
that is reported as such, not as support for counterfactual baselines.

## Amendment (2026-10-11): five-number budget

The first 50-problem five-number launch (Pod `99g55i8ft78gzo`) lost its network
volume to input/output errors after about 4 hours 15 minutes and produced no
downloadable output. The user approved raising the cumulative five-number
ceiling from `$10` to `$15` for one relaunch. No other part of the design
changes, and the decision to relaunch did not depend on estimator outcomes.
