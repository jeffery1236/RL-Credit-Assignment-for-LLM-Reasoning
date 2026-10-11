"""Tests for the Phase 3 confirmatory shared-baseline benchmark."""

import json
from types import SimpleNamespace
from typing import ClassVar

import pytest

from analysis.credit_estimator_fidelity import CHILD_AVERAGE_ESTIMATOR
from env.countdown import allowed_actions
from experiments import benchmark_credit_estimator_confirmatory as confirmatory
from experiments.benchmark_credit_estimator_confirmatory import (
    build_arg_parser,
    decision_scope,
    main,
    run_confirmatory_benchmark,
    select_problems_by_canonical_hash,
)
from experiments.benchmark_credit_estimator_fidelity import (
    select_phase3_validation_problems,
)

PROBLEM_ROWS = (
    {"canonical_hash": "c-hash", "n_values": 4, "target": 10, "values": [1, 2, 3, 4]},
    {"canonical_hash": "a-hash", "n_values": 4, "target": 24, "values": [2, 3, 4, 6]},
    {"canonical_hash": "b-hash", "n_values": 4, "target": 7, "values": [1, 1, 5, 9]},
    {"canonical_hash": "five", "n_values": 5, "target": 30, "values": [1, 2, 3, 4, 5]},
)


class _FakeScorer:
    """A deterministic scorer that prefers the first legal action."""

    load_calls = 0
    scored_state_counts: ClassVar[list[int]] = []

    def __init__(self):
        self.metadata = SimpleNamespace(
            model_repository="fake/repository",
            model_revision="fake-model-revision",
            tokenizer_repository="fake/repository",
            tokenizer_revision="fake-tokenizer-revision",
        )

    @classmethod
    def load(cls, *args, **kwargs):
        cls.load_calls += 1
        return cls()

    def score_states(self, states, *, batch_size, menu_ordering_id):
        self.scored_state_counts.append(len(states))
        records = []
        for state in states:
            actions = allowed_actions(state)
            weights = [2.0 if index == 0 else 1.0 for index in range(len(actions))]
            records.append(
                SimpleNamespace(
                    state=state,
                    probabilities={
                        action: weight / sum(weights)
                        for action, weight in zip(actions, weights, strict=True)
                    },
                )
            )
        return tuple(records)


class _ScorerMustNotLoad:
    @classmethod
    def load(cls, *args, **kwargs):
        raise AssertionError("complete checkpoints must not load the scorer")


@pytest.fixture
def dataset_path(tmp_path):
    path = tmp_path / "validation.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in PROBLEM_ROWS))
    return path


@pytest.fixture
def fake_scorer(monkeypatch):
    _FakeScorer.load_calls = 0
    _FakeScorer.scored_state_counts = []
    monkeypatch.setattr(
        "inference.huggingface_allowed_action_scorer.HuggingFaceAllowedActionScorer",
        _FakeScorer,
    )
    return _FakeScorer


def _arguments(dataset_path, output_directory, *extra):
    return [
        "--validation-dataset",
        str(dataset_path),
        "--output",
        str(output_directory),
        "--number-count",
        "4",
        "--bootstrap-replicates",
        "20",
        *extra,
    ]


def test_offset_selects_the_next_unused_hash_ordered_rows(dataset_path):
    first = select_phase3_validation_problems(dataset_path, count=1)
    next_two = select_phase3_validation_problems(dataset_path, count=2, offset=1)

    assert [problem.canonical_hash for problem in first] == ["a-hash"]
    assert [problem.canonical_hash for problem in next_two] == ["b-hash", "c-hash"]
    with pytest.raises(ValueError, match="after offset 2"):
        select_phase3_validation_problems(dataset_path, count=2, offset=2)


def test_explicit_hashes_must_name_distinct_problems_of_the_number_count(dataset_path):
    selected = select_problems_by_canonical_hash(
        dataset_path, number_count=5, canonical_hashes=["five"]
    )

    assert [problem.state.values for problem in selected] == [(1, 2, 3, 4, 5)]
    with pytest.raises(ValueError, match="missing"):
        select_problems_by_canonical_hash(
            dataset_path, number_count=4, canonical_hashes=["five"]
        )
    with pytest.raises(ValueError, match="distinct"):
        select_problems_by_canonical_hash(
            dataset_path, number_count=4, canonical_hashes=["a-hash", "a-hash"]
        )


def test_only_the_predeclared_slices_are_confirmatory():
    parser = build_arg_parser()
    required = ["--validation-dataset", "d", "--output", "o"]

    def scope(*extra):
        return decision_scope(parser.parse_args([*required, *extra]))

    assert scope("--number-count", "4", "--problem-offset", "50", "--problem-count", "50") == (
        "confirmatory"
    )
    assert scope("--number-count", "5", "--problem-count", "50") == "confirmatory"
    assert scope("--number-count", "5", "--problem-count", "20") == "exploratory"
    assert scope("--number-count", "4", "--problem-count", "50") == "exploratory"
    assert scope("--number-count", "6", "--canonical-hash", "x") == "feasibility-canary"


def test_run_writes_predeclared_gates_and_ties_within_state_k16_with_child_average(
    dataset_path, tmp_path, fake_scorer
):
    output_directory = tmp_path / "four-number"

    main(_arguments(dataset_path, output_directory, "--problem-count", "3"))

    artifact = json.loads(
        (output_directory / "phase3_credit_estimator_confirmatory.json").read_text()
    )
    assert artifact["status"] == "completed"
    assert artifact["selection_depths"] == [0, 1]
    assert artifact["primary_gate"]["decision"] in {"CONFIRMED", "NOT-CONFIRMED"}
    assert set(artifact["secondary_gates"]) == {"baseline_value", "cross_state_capability"}
    assert artifact["secondary_gates"]["baseline_value"]["comparator"] == (
        CHILD_AVERAGE_ESTIMATOR
    )
    # A baseline shared by every move at a state cannot reorder those moves.
    within_state = artifact["within_state_fidelity_by_estimator"]
    assert within_state["mc_reset_k16"] == within_state[CHILD_AVERAGE_ESTIMATOR]
    assert artifact["within_state_bootstrap"]["by_estimator"]["mc_reset_k16"] == (
        artifact["within_state_bootstrap"]["by_estimator"][CHILD_AVERAGE_ESTIMATOR]
    )
    manifest = json.loads((output_directory / "run_manifest.json").read_text())
    assert manifest["checkpoint_configuration"]["number_count"] == 4
    assert manifest["checkpoint_configuration"]["seed"] == 20_261_010
    checkpoint = json.loads((output_directory / "problems" / "a-hash.json").read_text())
    assert checkpoint["selection"]["depths"] == [0, 1]
    for state in checkpoint["selection"]["selected_credit_states"]:
        assert len(state["shared_parent_outcomes"]) == 16
    assert {path.name for path in (output_directory / "plots").glob("*.svg")} == {
        "within_state_fidelity.svg",
        "cross_state_fidelity.svg",
        "fidelity_by_depth.svg",
    }
    report = (output_directory / "phase3_credit_estimator_confirmatory.md").read_text()
    assert "After-only ×16" in report
    progress = json.loads((output_directory / "run_progress.json").read_text())
    assert progress["status"] == "completed"


def test_nested_prefix_reuses_checkpoints_and_cache_only_rerun_is_identical(
    dataset_path, tmp_path, fake_scorer, monkeypatch
):
    output_directory = tmp_path / "five-number-style-prefixes"
    main(_arguments(dataset_path, output_directory, "--problem-count", "1"))
    first_problem_scorings = len(fake_scorer.scored_state_counts)
    first_checkpoint = (output_directory / "problems" / "a-hash.json").read_bytes()

    main(_arguments(dataset_path, output_directory, "--problem-count", "3"))

    # Only the two new problems were scored, five menu orderings each.
    assert len(fake_scorer.scored_state_counts) == first_problem_scorings + 10
    assert (output_directory / "problems" / "a-hash.json").read_bytes() == first_checkpoint
    summary_path = output_directory / "phase3_credit_estimator_confirmatory.json"
    complete_summary = summary_path.read_bytes()

    monkeypatch.setattr(
        "inference.huggingface_allowed_action_scorer.HuggingFaceAllowedActionScorer",
        _ScorerMustNotLoad,
    )
    main(_arguments(dataset_path, output_directory, "--problem-count", "3"))
    assert summary_path.read_bytes() == complete_summary


def test_a_changed_seed_refuses_to_reuse_the_run_manifest(
    dataset_path, tmp_path, fake_scorer
):
    output_directory = tmp_path / "seeded"
    main(_arguments(dataset_path, output_directory, "--problem-count", "1"))

    with pytest.raises(ValueError, match="manifest"):
        main(_arguments(dataset_path, output_directory, "--problem-count", "1", "--seed", "1"))


class _SteppingClock:
    """A monotonic clock that advances 1,000 seconds per reading."""

    def __init__(self):
        self.now = -1_000.0

    def __call__(self):
        self.now += 1_000.0
        return self.now


def test_deadline_stops_cleanly_and_the_next_run_resumes(
    dataset_path, tmp_path, fake_scorer, monkeypatch
):
    output_directory = tmp_path / "deadline"
    monkeypatch.setattr(confirmatory.time, "monotonic", _SteppingClock())
    args = build_arg_parser().parse_args(
        _arguments(
            dataset_path,
            output_directory,
            "--problem-count",
            "3",
            "--scoring-deadline-seconds",
            "1500",
        )
    )

    # The run starts at 0 s, checks the first problem at 1,000 s and the second
    # at 2,000 s, which is past the 1,500 s deadline.
    progress = run_confirmatory_benchmark(args)

    assert progress["status"] == "incomplete"
    assert progress["remaining_canonical_hashes"] == ["b-hash", "c-hash"]
    assert (output_directory / "problems" / "a-hash.json").exists()
    assert not (output_directory / "phase3_credit_estimator_confirmatory.json").exists()

    monkeypatch.setattr(confirmatory.time, "monotonic", lambda: 0.0)
    resumed = run_confirmatory_benchmark(args)
    assert resumed["status"] == "completed"


def test_deadline_refuses_a_problem_that_cannot_finish_at_all(
    dataset_path, tmp_path, fake_scorer, monkeypatch
):
    monkeypatch.setattr(confirmatory.time, "monotonic", _SteppingClock())
    args = build_arg_parser().parse_args(
        _arguments(
            dataset_path,
            tmp_path / "too-slow",
            "--problem-count",
            "1",
            "--scoring-deadline-seconds",
            "10",
        )
    )

    with pytest.raises(ValueError, match="cannot finish"):
        run_confirmatory_benchmark(args)


def test_a_predeclared_slice_with_other_settings_is_only_exploratory():
    parser = build_arg_parser()
    slice_arguments = [
        "--validation-dataset", "d", "--output", "o",
        "--number-count", "4", "--problem-offset", "50", "--problem-count", "50",
    ]

    assert decision_scope(parser.parse_args(slice_arguments)) == "confirmatory"
    for changed_setting in (
        ["--seed", "1"],
        ["--bootstrap-seed", "1"],
        ["--bootstrap-replicates", "20"],
        ["--temperature", "0.7"],
    ):
        assert decision_scope(parser.parse_args([*slice_arguments, *changed_setting])) == (
            "exploratory"
        )


def test_a_resume_past_the_deadline_stops_cleanly_instead_of_raising(
    dataset_path, tmp_path, fake_scorer, monkeypatch
):
    output_directory = tmp_path / "resume"
    main(_arguments(dataset_path, output_directory, "--problem-count", "1"))
    # Reusing the cached first problem already reads past the deadline, but the
    # second problem alone could finish from a clean start.
    monkeypatch.setattr(confirmatory.time, "monotonic", _SteppingClock())
    args = build_arg_parser().parse_args(
        _arguments(
            dataset_path,
            output_directory,
            "--problem-count",
            "2",
            "--scoring-deadline-seconds",
            "500",
        )
    )

    progress = run_confirmatory_benchmark(args)

    assert progress["status"] == "incomplete"
    assert progress["remaining_canonical_hashes"] == ["b-hash"]
