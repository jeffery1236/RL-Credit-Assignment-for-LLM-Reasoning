"""Tests for the model-free Phase 3 horizon feasibility profile."""

import pytest

from analysis.credit_estimator_fidelity import informative_selection_depths
from env.countdown import State, is_terminal
from experiments.profile_phase3_horizon_feasibility import (
    ProblemFeasibility,
    nested_prefix_projections,
    profile_problem,
    projected_scoring_hours,
    select_six_number_canary,
    six_number_canary_decision,
    summarize_stratum,
)
from oracle.evaluation import build_reasoning_dag


def _profile(
    canonical_hash,
    *,
    n_values=6,
    nonterminal_state_count=100,
    exceeds_node_limit=False,
    eligible_depths=(0, 1, 2, 3),
):
    if exceeds_node_limit:
        return ProblemFeasibility(
            canonical_hash=canonical_hash,
            source_row_index=0,
            n_values=n_values,
            exceeds_node_limit=True,
            node_count=None,
            nonterminal_state_count=None,
            oracle_seconds=None,
            eligible_state_count_by_depth=None,
            projected_scoring_hours=None,
        )
    return ProblemFeasibility(
        canonical_hash=canonical_hash,
        source_row_index=0,
        n_values=n_values,
        exceeds_node_limit=False,
        node_count=2 * nonterminal_state_count,
        nonterminal_state_count=nonterminal_state_count,
        oracle_seconds=0.1,
        eligible_state_count_by_depth={str(depth): 1 for depth in eligible_depths},
        projected_scoring_hours=projected_scoring_hours(nonterminal_state_count),
    )


def test_informative_depths_exclude_the_final_decision():
    assert informative_selection_depths(4) == (0, 1)
    assert informative_selection_depths(5) == (0, 1, 2)
    assert informative_selection_depths(6) == (0, 1, 2, 3)
    with pytest.raises(ValueError, match="three"):
        informative_selection_depths(2)


def test_profile_counts_the_same_states_the_benchmark_scores():
    row = {"canonical_hash": "h", "n_values": 4, "target": 24, "values": [1, 2, 3, 4]}

    profile = profile_problem(row, 7)

    reasoning_dag = build_reasoning_dag(State(values=(1, 2, 3, 4), target=24))
    nonterminal_count = sum(
        not is_terminal(state) for state in reasoning_dag.topological_order()
    )
    assert profile.node_count == reasoning_dag.node_count
    assert profile.nonterminal_state_count == nonterminal_count
    assert profile.projected_scoring_hours == pytest.approx(
        nonterminal_count * 5 / 5.88 / 3600
    )
    # The root is the only depth-0 state and four numbers give it six pairs.
    assert profile.eligible_state_count_by_depth["0"] == 1
    assert profile.has_eligible_state_at_every_informative_depth


def test_stratum_stops_when_more_than_five_percent_exceed_the_node_limit():
    nineteen_fit = [_profile(f"h{index:02d}") for index in range(19)]

    one_in_twenty = summarize_stratum([*nineteen_fit, _profile("x", exceeds_node_limit=True)])
    two_in_twenty = summarize_stratum(
        [*nineteen_fit[:18], *(_profile(f"x{i}", exceeds_node_limit=True) for i in range(2))]
    )

    assert one_in_twenty["is_stopped_by_node_limit"] is False
    assert two_in_twenty["is_stopped_by_node_limit"] is True


def test_prefix_with_an_unscorable_problem_has_no_projection():
    profiles = [
        _profile("a", n_values=5, nonterminal_state_count=1_000),
        _profile("b", n_values=5, exceeds_node_limit=True),
    ]

    projections = nested_prefix_projections(profiles, (1, 2, 3))

    assert projections["1"]["projected_hours"] == pytest.approx(
        projected_scoring_hours(1_000)
    )
    assert projections["2"]["projected_hours"] is None
    assert projections["3"]["projected_hours"] is None


def test_six_number_canary_is_the_smallest_fully_eligible_problem():
    profiles = [
        _profile("smallest-but-missing-depth-3", nonterminal_state_count=10, eligible_depths=(0, 1, 2)),
        _profile("over-limit", exceeds_node_limit=True),
        _profile("b-tied", nonterminal_state_count=50),
        _profile("a-tied", nonterminal_state_count=50),
        _profile("larger", nonterminal_state_count=60),
    ]

    assert select_six_number_canary(profiles).canonical_hash == "a-tied"


def test_six_number_canary_refuses_above_the_time_ceiling():
    too_slow = _profile("slow", nonterminal_state_count=30_000)

    decision = six_number_canary_decision(too_slow)

    assert too_slow.projected_scoring_hours > 6.0
    assert decision["is_runnable"] is False
    assert six_number_canary_decision(None)["is_runnable"] is False


def test_six_number_canary_is_never_runnable_when_its_stratum_is_stopped():
    decision = six_number_canary_decision(
        _profile("small", nonterminal_state_count=10), is_stratum_stopped=True
    )

    assert decision["is_runnable"] is False
    assert "node-limit" in decision["reason"]
