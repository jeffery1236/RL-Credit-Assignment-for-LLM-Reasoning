# Phase 3 confirmatory benchmark: 6 numbers

Scope: **feasibility-canary**, 1 problem(s)<br>
Official result: **CONFIRMED**

## How to read this report

- **One rollout** scores a move with one simulated game after taking it.
- **Before/after ×K** averages K games after the move and subtracts the
  average of K games from the position before it. Every move at a
  position shares the same before-games.
- **After-only ×16** averages 16 games after the move and subtracts
  nothing. It isolates what the before-games add.
- **Ranking within a position** asks whether a method orders the moves
  at one position correctly. A shared before-estimate cannot change this
  order, so Before/after ×16 and After-only ×16 always tie here.
- **Ranking across positions** pools every move from every position.
  Only here can the before-estimate help, by putting moves from easy
  and hard positions on one scale.

## Official decision check (ranking within a position)
- Before/after ×16 vs one rollout: **CONFIRMED**, typical improvement 0.144, won 100.0% of resampled trials
- Required: improvement of at least 0.100 and wins in at least 80.0%

## Predeclared secondary checks (ranking across positions)
- Before/after ×16 vs After-only ×16: **PASS**, typical improvement 0.280, won 100.0% of resampled trials
- Before/after ×16 vs one rollout: **PASS**, typical improvement 0.380, won 100.0% of resampled trials

These never override the official result.

## Ranking accuracy within a position
- One rollout: 0.593
- Before/after ×1: 0.593
- Before/after ×2: 0.640
- Before/after ×4: 0.688
- Before/after ×8: 0.747
- Before/after ×16: 0.749
- After-only ×16: 0.749

## Ranking accuracy across positions
- One rollout: 0.574
- Before/after ×1: 0.844
- Before/after ×2: 0.870
- Before/after ×4: 0.877
- Before/after ×8: 0.890
- Before/after ×16: 0.975
- After-only ×16: 0.692

## How often the score has the right sign

Counts moves that truly help or hurt, and asks whether the method's
average score points the same way.

- One rollout: 6/60 (10.0%)
- Before/after ×1: 40/60 (66.7%)
- Before/after ×2: 43/60 (71.7%)
- Before/after ×4: 43/60 (71.7%)
- Before/after ×8: 52/60 (86.7%)
- Before/after ×16: 54/60 (90.0%)
- After-only ×16: 7/60 (11.7%)

## Benchmark B's original design on these problems

A separate before-estimate per move, as Benchmark B predeclared:
- Before/after ×16 vs one rollout: **CAPABLE**, typical improvement 0.125, won 96.1% of resampled trials

## Compute

- Scoring throughput: 12.80 state scorings per second
