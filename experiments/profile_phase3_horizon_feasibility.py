"""Profile exact-oracle feasibility of five- and six-number Phase 3 problems.

Key Terms:
- Nonterminal state: a DAG state with at least one legal merge. The language
  model must score each one once per menu ordering before any rollout is drawn.
- Eligible state: a nonterminal state with at least three legal actions, the
  minimum the stratified selection accepts.
- Informative depths: decision depths 0 through `n_values - 3`; the final
  decision is excluded because its rollouts are deterministic.
- Projected scoring hours: nonterminal states times menu orderings, divided by
  the measured state-scorings per second.

The profile never loads a model or draws a rollout, so it runs before any paid
compute and cannot see estimator outcomes. Problems are ordered by canonical
hash so the five-number nested prefixes match the benchmark's selection order.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from analysis.credit_estimator_fidelity import informative_selection_depths
from env.countdown import Action, State, allowed_actions, is_terminal
from experiments.benchmark_credit_estimator_fidelity import PHASE2_MENU_ORDERING_IDS
from oracle.evaluation import DagLimitExceeded, build_reasoning_dag
from oracle.float_policy_evaluation import FloatPolicyEvaluator

# Measured on the Phase 3 Benchmark B run (RTX 2000 Ada, batch size 1).
MEASURED_STATE_SCORINGS_PER_SECOND = 5.88
HOURLY_RATE_USD = 0.24
MAXIMUM_LIMIT_EXCEEDED_FRACTION = 0.05
FIVE_NUMBER_PREFIX_SIZES = (5, 20, 50)
SIX_NUMBER_CANARY_MAXIMUM_HOURS = 6.0
SIX_NUMBER_CANARY_MAXIMUM_COST_USD = 5.0


class _UniformFloatPolicy:
    """Equal float probability on every legal action, for oracle timing only."""

    def action_probs(
        self,
        state: State,
        actions: tuple[Action, ...],
    ) -> Mapping[Action, float]:
        return {action: 1.0 / len(actions) for action in actions}


@dataclass(frozen=True, slots=True)
class ProblemFeasibility:
    """Exact-oracle size, timing, and depth coverage for one problem."""

    canonical_hash: str
    source_row_index: int
    n_values: int
    exceeds_node_limit: bool
    # None when the DAG exceeded the node limit and was never completed.
    node_count: int | None
    nonterminal_state_count: int | None
    oracle_seconds: float | None
    eligible_state_count_by_depth: dict[str, int] | None
    projected_scoring_hours: float | None

    @property
    def has_eligible_state_at_every_informative_depth(self) -> bool:
        """Report whether selection can fill every informative depth."""
        if self.eligible_state_count_by_depth is None:
            return False
        return all(
            self.eligible_state_count_by_depth.get(str(depth), 0) > 0
            for depth in informative_selection_depths(self.n_values)
        )


def projected_scoring_hours(nonterminal_state_count: int) -> float:
    """Project policy-table scoring time across every menu ordering."""
    return (
        nonterminal_state_count
        * len(PHASE2_MENU_ORDERING_IDS)
        / MEASURED_STATE_SCORINGS_PER_SECOND
        / 3600.0
    )


def profile_problem(dataset_row: Mapping[str, object], source_row_index: int) -> ProblemFeasibility:
    """Build one complete DAG and time an exact policy evaluation over it."""
    root = State(values=tuple(dataset_row["values"]), target=int(dataset_row["target"]))
    canonical_hash = str(dataset_row["canonical_hash"])
    n_values = int(dataset_row["n_values"])
    started_at = time.perf_counter()
    try:
        reasoning_dag = build_reasoning_dag(root)
    except DagLimitExceeded:
        return ProblemFeasibility(
            canonical_hash=canonical_hash,
            source_row_index=source_row_index,
            n_values=n_values,
            exceeds_node_limit=True,
            node_count=None,
            nonterminal_state_count=None,
            oracle_seconds=None,
            eligible_state_count_by_depth=None,
            projected_scoring_hours=None,
        )
    evaluator = FloatPolicyEvaluator(_UniformFloatPolicy(), reasoning_dag)
    nonterminal_states = [
        state for state in reasoning_dag.topological_order() if not is_terminal(state)
    ]
    for state in nonterminal_states:
        for action in allowed_actions(state):
            evaluator.a_pi(state, action)
    oracle_seconds = time.perf_counter() - started_at

    eligible_state_count_by_depth: dict[str, int] = {}
    for state in nonterminal_states:
        if len(allowed_actions(state)) >= 3:
            depth = str(reasoning_dag.nodes[state].depth)
            eligible_state_count_by_depth[depth] = (
                eligible_state_count_by_depth.get(depth, 0) + 1
            )
    return ProblemFeasibility(
        canonical_hash=canonical_hash,
        source_row_index=source_row_index,
        n_values=n_values,
        exceeds_node_limit=False,
        node_count=reasoning_dag.node_count,
        nonterminal_state_count=len(nonterminal_states),
        oracle_seconds=oracle_seconds,
        eligible_state_count_by_depth=dict(sorted(eligible_state_count_by_depth.items())),
        projected_scoring_hours=projected_scoring_hours(len(nonterminal_states)),
    )


def _quantile(values: Sequence[float], fraction: float) -> float:
    """Return the nearest-rank quantile of a nonempty sequence."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))]


def summarize_stratum(profiles: Sequence[ProblemFeasibility]) -> dict[str, object]:
    """Summarize one number-count stratum and apply its node-limit stop gate."""
    completed = [profile for profile in profiles if not profile.exceeds_node_limit]
    limit_exceeded_count = len(profiles) - len(completed)
    limit_exceeded_fraction = limit_exceeded_count / len(profiles)
    summary: dict[str, object] = {
        "problem_count": len(profiles),
        "limit_exceeded_count": limit_exceeded_count,
        "limit_exceeded_fraction": limit_exceeded_fraction,
        "is_stopped_by_node_limit": (
            limit_exceeded_fraction > MAXIMUM_LIMIT_EXCEEDED_FRACTION
        ),
        "fully_eligible_problem_count": sum(
            profile.has_eligible_state_at_every_informative_depth for profile in completed
        ),
    }
    if completed:
        for field_name in ("node_count", "nonterminal_state_count", "oracle_seconds"):
            values = [float(getattr(profile, field_name)) for profile in completed]
            summary[field_name] = {
                "p50": _quantile(values, 0.5),
                "p90": _quantile(values, 0.9),
                "maximum": max(values),
            }
        summary["projected_scoring_hours"] = {
            "p50": _quantile([p.projected_scoring_hours for p in completed], 0.5),
            "total": math.fsum(p.projected_scoring_hours for p in completed),
        }
    return summary


def nested_prefix_projections(
    profiles: Sequence[ProblemFeasibility],
    prefix_sizes: Sequence[int],
) -> dict[str, dict[str, float | None]]:
    """Project scoring hours and cost for each hash-ordered problem prefix.

    A prefix containing a problem over the node limit has no projection,
    because that problem can never be scored exactly.
    """
    ordered = sorted(profiles, key=lambda profile: profile.canonical_hash)
    projections: dict[str, dict[str, float | None]] = {}
    for prefix_size in prefix_sizes:
        prefix = ordered[:prefix_size]
        if len(prefix) < prefix_size or any(p.exceeds_node_limit for p in prefix):
            projections[str(prefix_size)] = {"projected_hours": None, "projected_cost_usd": None}
            continue
        hours = math.fsum(p.projected_scoring_hours for p in prefix)
        projections[str(prefix_size)] = {
            "projected_hours": hours,
            "projected_cost_usd": hours * HOURLY_RATE_USD,
        }
    return projections


def select_six_number_canary(
    profiles: Sequence[ProblemFeasibility],
) -> ProblemFeasibility | None:
    """Pick the smallest fully eligible six-number problem, by canonical hash on ties."""
    candidates = [
        profile
        for profile in profiles
        if profile.n_values == 6
        and not profile.exceeds_node_limit
        and profile.has_eligible_state_at_every_informative_depth
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda profile: (profile.nonterminal_state_count, profile.canonical_hash),
    )


def six_number_canary_decision(
    canary: ProblemFeasibility | None,
    *,
    is_stratum_stopped: bool = False,
) -> dict[str, object]:
    """Apply the node-limit stop and the time and cost ceilings to the canary."""
    if is_stratum_stopped:
        return {"is_runnable": False, "reason": "the six-number stratum hit its node-limit stop"}
    if canary is None:
        return {"is_runnable": False, "reason": "no fully eligible six-number problem"}
    projected_cost = canary.projected_scoring_hours * HOURLY_RATE_USD
    is_runnable = (
        canary.projected_scoring_hours <= SIX_NUMBER_CANARY_MAXIMUM_HOURS
        and projected_cost <= SIX_NUMBER_CANARY_MAXIMUM_COST_USD
    )
    return {
        "is_runnable": is_runnable,
        "reason": (
            "within the predeclared time and cost ceilings"
            if is_runnable
            else "projected scoring exceeds the predeclared time or cost ceiling"
        ),
        "canonical_hash": canary.canonical_hash,
        "nonterminal_state_count": canary.nonterminal_state_count,
        "projected_hours": canary.projected_scoring_hours,
        "projected_cost_usd": projected_cost,
    }


def profile_horizon_feasibility(
    validation_dataset_path: Path,
    *,
    number_counts: Sequence[int],
) -> dict[str, object]:
    """Profile every validation problem with the requested number counts."""
    profiles: list[ProblemFeasibility] = []
    for source_row_index, line in enumerate(validation_dataset_path.read_text().splitlines()):
        if not line:
            continue
        dataset_row = json.loads(line)
        if dataset_row["n_values"] in number_counts:
            profiles.append(profile_problem(dataset_row, source_row_index))
    profiles.sort(key=lambda profile: (profile.n_values, profile.canonical_hash))

    profiles_by_count = {
        count: [profile for profile in profiles if profile.n_values == count]
        for count in number_counts
    }
    report: dict[str, object] = {
        "artifact_version": "1.0",
        "measured_state_scorings_per_second": MEASURED_STATE_SCORINGS_PER_SECOND,
        "menu_ordering_count": len(PHASE2_MENU_ORDERING_IDS),
        "hourly_rate_usd": HOURLY_RATE_USD,
        "maximum_limit_exceeded_fraction": MAXIMUM_LIMIT_EXCEEDED_FRACTION,
        "strata": {
            str(count): {
                "informative_depths": list(informative_selection_depths(count)),
                **summarize_stratum(count_profiles),
            }
            for count, count_profiles in profiles_by_count.items()
            if count_profiles
        },
        "problems": [
            {
                **asdict(profile),
                "has_eligible_state_at_every_informative_depth": (
                    profile.has_eligible_state_at_every_informative_depth
                ),
            }
            for profile in profiles
        ],
    }
    if profiles_by_count.get(5):
        report["five_number_prefix_projections"] = nested_prefix_projections(
            profiles_by_count[5], FIVE_NUMBER_PREFIX_SIZES
        )
    if profiles_by_count.get(6):
        report["six_number_canary"] = six_number_canary_decision(
            select_six_number_canary(profiles_by_count[6]),
            is_stratum_stopped=bool(report["strata"]["6"]["is_stopped_by_node_limit"]),
        )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Write the horizon feasibility profile as canonical JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--number-counts", type=int, nargs="+", default=[5, 6])
    args = parser.parse_args(argv)
    report = profile_horizon_feasibility(
        args.validation_dataset, number_counts=args.number_counts
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
