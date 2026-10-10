# Phase 3 confirmatory benchmark: 4 numbers

Scope: **confirmatory**, 50 problem(s)<br>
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
- Before/after ×16 vs one rollout: **CONFIRMED**, typical improvement 0.181, won 100.0% of resampled trials
- Required: improvement of at least 0.100 and wins in at least 80.0%

## Predeclared secondary checks (ranking across positions)
- Before/after ×16 vs After-only ×16: **PASS**, typical improvement 0.383, won 100.0% of resampled trials
- Before/after ×16 vs one rollout: **PASS**, typical improvement 0.422, won 100.0% of resampled trials

These never override the official result.

## Ranking accuracy within a position
- One rollout: 0.609
- Before/after ×1: 0.609
- Before/after ×2: 0.676
- Before/after ×4: 0.724
- Before/after ×8: 0.739
- Before/after ×16: 0.799
- After-only ×16: 0.799

## Ranking accuracy across positions
- One rollout: 0.505
- Before/after ×1: 0.771
- Before/after ×2: 0.815
- Before/after ×4: 0.876
- Before/after ×8: 0.921
- Before/after ×16: 0.940
- After-only ×16: 0.549

## How often the score has the right sign

Counts moves that truly help or hurt, and asks whether the method's
average score points the same way.

- One rollout: 127/1280 (9.9%)
- Before/after ×1: 382/1280 (29.8%)
- Before/after ×2: 477/1280 (37.3%)
- Before/after ×4: 601/1280 (47.0%)
- Before/after ×8: 679/1280 (53.0%)
- Before/after ×16: 731/1280 (57.1%)
- After-only ×16: 149/1280 (11.6%)

## Benchmark B's original design on these problems

A separate before-estimate per move, as Benchmark B predeclared:
- Before/after ×16 vs one rollout: **NOT-DEMONSTRATED**, typical improvement -0.168, won 0.8% of resampled trials

## Compute

- Scoring throughput: 13.15 state scorings per second
