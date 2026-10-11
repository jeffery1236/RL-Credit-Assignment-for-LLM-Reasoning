"""Run the Phase 3 confirmatory shared-baseline benchmark on unseen problems.

Key Terms:
- Benchmark C: the predeclared retest of Benchmark B's post-hoc finding on
  four-number validation problems that no earlier benchmark scored.
- Horizon run: the same benchmark on five- or six-number problems, asking
  whether the finding survives longer chains of decisions.
- Shared parent pool: one set of rollouts from a state before any move, used
  as the baseline for every move at that state. It is the primary design here.
- Per-action parent pools: Benchmark B's predeclared design, an independent
  parent pool per move. Reported only as a replication check.
- Decision scope: `confirmatory` for the two predeclared 50-problem slices,
  `exploratory` for smaller prefixes, and `feasibility-canary` for problems
  chosen by explicit hash.
- Scoring deadline: wall-clock seconds after which no new problem starts
  scoring, so a Pod stops cleanly and the next launch resumes.

Problems are scored one at a time and checkpointed under `problems/` by
canonical hash. The cache identity excludes which slice of problems was
requested, so nested prefixes (5, then 20, then 50) reuse earlier problems.
The aggregate is written only after every selected problem has a checkpoint;
until then the run records its progress and stops.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from analysis.credit_estimator_fidelity import (
    CHILD_AVERAGE_ESTIMATOR,
    CONFIRMATORY_ESTIMATOR_ORDER,
    PHASE3_ESTIMATOR_ORDER,
    ROLLOUT_COST_BY_ESTIMATOR,
    SelectedCreditState,
    bootstrap_problem_clustered_fidelity,
    cross_state_rank_fidelity,
    informative_selection_depths,
    paired_fidelity_improvement,
    sign_agreement,
    within_state_rank_fidelity,
)
from env.countdown import DEFAULT_RULES, State, is_terminal
from experiments.benchmark_credit_estimator_fidelity import (
    MINIMUM_BOOTSTRAP_SUPPORT,
    MINIMUM_MEDIAN_FIDELITY_IMPROVEMENT,
    PHASE2_MENU_ORDERING_IDS,
    Phase3PilotProblem,
    StratifiedStateSample,
    _benchmark_b_fidelity_bootstrap_interval,
    _deserialize_menu_averaged_policy,
    _MenuAveragedActionPolicy,
    _pivotal_action_detection_record,
    _scorer_metadata,
    _serialize_menu_averaged_policy,
    _serialize_stratified_state_samples,
    _validate_stratified_checkpoint,
    _write_svg_plot,
    passes_fidelity_gate,
    phase3_estimator_plot_label,
    phase3_problem_artifact_path,
    sample_stratified_state_samples,
    score_menu_averaged_policy_table,
    select_phase3_validation_problems,
    with_shared_parent_baseline,
)
from experiments.profile_phase3_horizon_feasibility import (
    MEASURED_STATE_SCORINGS_PER_SECOND,
)
from oracle.evaluation import build_reasoning_dag
from oracle.float_policy_evaluation import FloatPolicyEvaluator
from policies.allowed_action_llm_policy import (
    PROMPT_VERSION,
    serialize_rules,
    serialize_state,
)

CONFIRMATORY_SUMMARY_NAME = "phase3_credit_estimator_confirmatory.json"
CONFIRMATORY_COMPACT_SUMMARY_NAME = "phase3_credit_estimator_confirmatory_summary.json"
CONFIRMATORY_REPORT_NAME = "phase3_credit_estimator_confirmatory.md"
RUN_MANIFEST_NAME = "run_manifest.json"
RUN_PROGRESS_NAME = "run_progress.json"
# (number count, hash-order offset, problem count) of the predeclared slices.
PREDECLARED_CONFIRMATORY_SLICES = frozenset({(4, 50, 50), (5, 0, 50)})
PREDECLARED_RUN_SETTINGS = {
    "seed": 20_261_010,
    "bootstrap_seed": 20_261_011,
    "bootstrap_replicates": 1_000,
    "estimator_pool_size": 16,
    "temperature": 1.0,
    "model": "Qwen/Qwen3.5-4B",
}


def select_problems_by_canonical_hash(
    validation_dataset_path: Path,
    *,
    number_count: int,
    canonical_hashes: Sequence[str],
) -> tuple[Phase3PilotProblem, ...]:
    """Select explicitly named validation problems, in the order given."""
    problems_by_hash: dict[str, Phase3PilotProblem] = {}
    for source_row_index, line in enumerate(validation_dataset_path.read_text().splitlines()):
        if not line:
            continue
        dataset_row = json.loads(line)
        if dataset_row["n_values"] != number_count:
            continue
        problems_by_hash[str(dataset_row["canonical_hash"])] = Phase3PilotProblem(
            canonical_hash=str(dataset_row["canonical_hash"]),
            source_row_index=source_row_index,
            state=State(
                values=tuple(dataset_row["values"]), target=int(dataset_row["target"])
            ),
        )
    missing_hashes = [h for h in canonical_hashes if h not in problems_by_hash]
    if missing_hashes or len(set(canonical_hashes)) != len(canonical_hashes):
        raise ValueError(
            f"Canonical hashes must be distinct {number_count}-number validation "
            f"problems; missing {missing_hashes}"
        )
    return tuple(problems_by_hash[h] for h in canonical_hashes)


def decision_scope(args: argparse.Namespace) -> str:
    """Name how much weight the run's gate decision may carry.

    A predeclared slice run with any non-predeclared setting is exploratory.
    """
    if args.canonical_hash:
        return "feasibility-canary"
    is_predeclared_slice = (
        args.number_count,
        args.problem_offset,
        args.problem_count,
    ) in PREDECLARED_CONFIRMATORY_SLICES
    has_predeclared_settings = all(
        getattr(args, name) == value for name, value in PREDECLARED_RUN_SETTINGS.items()
    )
    if is_predeclared_slice and has_predeclared_settings:
        return "confirmatory"
    return "exploratory"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the confirmatory benchmark command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--number-count", type=int, choices=(4, 5, 6), required=True)
    parser.add_argument("--problem-offset", type=int, default=0)
    parser.add_argument("--problem-count", type=int)
    parser.add_argument(
        "--canonical-hash",
        action="append",
        default=[],
        help="Select this problem explicitly; repeatable. Excludes offset/count.",
    )
    parser.add_argument("--estimator-pool-size", type=int, default=16)
    parser.add_argument("--bootstrap-replicates", type=int, default=1_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_261_011)
    parser.add_argument("--seed", type=int, default=20_261_010)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--scoring-deadline-seconds",
        type=float,
        help="Do not start scoring a problem projected to finish after this.",
    )
    return parser


def _select_problems(args: argparse.Namespace) -> tuple[Phase3PilotProblem, ...]:
    if args.canonical_hash:
        if args.problem_count is not None or args.problem_offset != 0:
            raise ValueError("--canonical-hash excludes --problem-count and --problem-offset")
        return select_problems_by_canonical_hash(
            args.validation_dataset,
            number_count=args.number_count,
            canonical_hashes=args.canonical_hash,
        )
    if args.problem_count is None:
        raise ValueError("--problem-count or --canonical-hash is required")
    return select_phase3_validation_problems(
        args.validation_dataset,
        count=args.problem_count,
        number_count=args.number_count,
        offset=args.problem_offset,
    )


def _static_checkpoint_configuration(args: argparse.Namespace) -> dict[str, object]:
    """Return the cache identity that does not depend on the loaded scorer."""
    return {
        "model": args.model,
        "temperature": args.temperature,
        "menu_ordering_ids": list(PHASE2_MENU_ORDERING_IDS),
        "estimator_pool_size": args.estimator_pool_size,
        "seed": args.seed,
        "prompt_version": PROMPT_VERSION,
        "rules": serialize_rules(DEFAULT_RULES),
        "number_count": args.number_count,
        "selection_depths": list(informative_selection_depths(args.number_count)),
    }


def _run_manifest(
    args: argparse.Namespace,
    scorer_metadata: Mapping[str, str],
) -> dict[str, object]:
    return {
        "artifact_version": "1.0",
        "benchmark": "confirmatory",
        "scorer_metadata": dict(scorer_metadata),
        "checkpoint_configuration": {
            **_static_checkpoint_configuration(args),
            "model_revision": scorer_metadata["model_revision"],
            "tokenizer_revision": scorer_metadata["tokenizer_revision"],
        },
    }


def _load_or_create_run_manifest(
    output_directory: Path,
    args: argparse.Namespace,
    scorer_metadata: Mapping[str, str] | None,
) -> dict[str, object]:
    """Reuse a manifest only if it matches this invocation and loaded scorer."""
    manifest_path = output_directory / RUN_MANIFEST_NAME
    if not manifest_path.exists():
        if scorer_metadata is None:
            raise ValueError("A run manifest is required for cache-only resume")
        manifest = _run_manifest(args, scorer_metadata)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        return manifest
    manifest = json.loads(manifest_path.read_text())
    metadata = manifest.get("scorer_metadata") if isinstance(manifest, dict) else None
    if (
        not isinstance(metadata, dict)
        or not all(
            isinstance(metadata.get(key), str) and metadata[key]
            for key in ("model_revision", "tokenizer_revision")
        )
        or manifest != _run_manifest(args, metadata)
    ):
        raise ValueError("Run manifest does not match this invocation")
    if scorer_metadata is not None and metadata != dict(scorer_metadata):
        raise ValueError("Run manifest does not match the loaded scorer")
    return manifest


def _write_progress(
    output_directory: Path,
    *,
    status: str,
    completed_hashes: Sequence[str],
    remaining_hashes: Sequence[str],
) -> dict[str, object]:
    progress = {
        "status": status,
        "completed_problem_count": len(completed_hashes),
        "remaining_problem_count": len(remaining_hashes),
        "remaining_canonical_hashes": list(remaining_hashes),
    }
    (output_directory / RUN_PROGRESS_NAME).write_text(
        json.dumps(progress, indent=2, sort_keys=True) + "\n"
    )
    return progress


def _gate_record(
    bootstrap: Any,
    *,
    metric: str,
    candidate: str,
    comparator: str,
    passing_decision: str,
    failing_decision: str,
) -> dict[str, object]:
    """Score one paired gate with the Phase 3 thresholds."""
    improvement = paired_fidelity_improvement(
        bootstrap, candidate=candidate, comparator=comparator
    )
    return {
        "metric": metric,
        "candidate": candidate,
        "comparator": comparator,
        "decision": (
            passing_decision if passes_fidelity_gate(improvement) else failing_decision
        ),
        "median_fidelity_improvement": improvement.median_improvement,
        "bootstrap_support": improvement.support,
        "minimum_median_fidelity_improvement": MINIMUM_MEDIAN_FIDELITY_IMPROVEMENT,
        "minimum_bootstrap_support": MINIMUM_BOOTSTRAP_SUPPORT,
        "dropped_replicate_count": bootstrap.dropped_replicate_count,
    }


def _bootstrap_record(bootstrap: Any) -> dict[str, object]:
    return {
        "by_estimator": {
            estimator: list(draws) for estimator, draws in bootstrap.by_estimator.items()
        },
        "interval_by_estimator": {
            estimator: _benchmark_b_fidelity_bootstrap_interval(draws)
            for estimator, draws in bootstrap.by_estimator.items()
        },
        "problem_draw_count": bootstrap.problem_draw_count,
        "dropped_replicate_count": bootstrap.dropped_replicate_count,
    }


def summarize_confirmatory_samples(
    samples: Sequence[StratifiedStateSample],
    *,
    selection_depths: Sequence[int],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    """Compute every predeclared Benchmark C statistic from raw state samples.

    Steps:
    1. Rebuild each state with its shared parent pool as the primary design.
    2. Bootstrap within-state and cross-state fidelity on identical resamples.
    3. Apply the primary gate and the two secondary gates.
    4. Replicate Benchmark B's per-action design as a descriptive check.
    5. Add descriptive metrics: per-depth fidelity, sign agreement, pivots.
    """
    # Step 1: the shared parent pool is the primary baseline here.
    shared_states = with_shared_parent_baseline(samples)
    per_action_states = tuple(sample.credit_state for sample in samples)

    # Step 2: the same seed gives both metrics the same raw resamples.
    within_state_bootstrap = bootstrap_problem_clustered_fidelity(
        shared_states,
        replicates=replicates,
        seed=seed,
        shared_parent_baseline=True,
        estimators=CONFIRMATORY_ESTIMATOR_ORDER,
    )
    cross_state_bootstrap = bootstrap_problem_clustered_fidelity(
        shared_states,
        replicates=replicates,
        seed=seed,
        shared_parent_baseline=True,
        estimators=CONFIRMATORY_ESTIMATOR_ORDER,
        metric="cross_state",
    )

    # Step 3: one primary gate; the secondary gates never override it.
    primary_gate = _gate_record(
        within_state_bootstrap,
        metric="within_state",
        candidate="mc_reset_k16",
        comparator="uniform",
        passing_decision="CONFIRMED",
        failing_decision="NOT-CONFIRMED",
    )
    secondary_gates = {
        "baseline_value": _gate_record(
            cross_state_bootstrap,
            metric="cross_state",
            candidate="mc_reset_k16",
            comparator=CHILD_AVERAGE_ESTIMATOR,
            passing_decision="PASS",
            failing_decision="FAIL",
        ),
        "cross_state_capability": _gate_record(
            cross_state_bootstrap,
            metric="cross_state",
            candidate="mc_reset_k16",
            comparator="uniform",
            passing_decision="PASS",
            failing_decision="FAIL",
        ),
    }

    # Step 4: Benchmark B's predeclared design, on these new problems.
    per_action_bootstrap = bootstrap_problem_clustered_fidelity(
        per_action_states, replicates=replicates, seed=seed
    )
    benchmark_b_design_replication = {
        "fidelity_by_estimator": {
            estimator: within_state_rank_fidelity(per_action_states, estimator)
            for estimator in PHASE3_ESTIMATOR_ORDER
        },
        "gate": _gate_record(
            per_action_bootstrap,
            metric="within_state",
            candidate="mc_reset_k16",
            comparator="uniform",
            passing_decision="CAPABLE",
            failing_decision="NOT-DEMONSTRATED",
        ),
    }

    # Step 5: descriptive metrics carry no gate.
    exact_advantages = [
        credit.exact_advantage for state in shared_states for credit in state.action_credits
    ]
    return {
        "selection_depths": list(selection_depths),
        "selected_state_count_by_depth": {
            str(depth): sum(state.depth == depth for state in shared_states)
            for depth in selection_depths
        },
        "selected_action_count_by_depth": {
            str(depth): sum(
                len(state.action_credits) for state in shared_states if state.depth == depth
            )
            for depth in selection_depths
        },
        "exact_advantage_distribution": {
            "count": len(exact_advantages),
            "minimum": min(exact_advantages),
            "median": float(median(exact_advantages)),
            "maximum": max(exact_advantages),
            "zero_count": sum(advantage == 0.0 for advantage in exact_advantages),
        },
        "rollout_cost_by_estimator": {
            **ROLLOUT_COST_BY_ESTIMATOR,
            CHILD_AVERAGE_ESTIMATOR: 16,
        },
        "within_state_fidelity_by_estimator": {
            estimator: within_state_rank_fidelity(shared_states, estimator)
            for estimator in CONFIRMATORY_ESTIMATOR_ORDER
        },
        "cross_state_fidelity_by_estimator": {
            estimator: cross_state_rank_fidelity(shared_states, estimator)
            for estimator in CONFIRMATORY_ESTIMATOR_ORDER
        },
        "within_state_fidelity_by_estimator_and_depth": {
            estimator: {
                str(depth): _fidelity_at_depth(shared_states, estimator, depth)
                for depth in selection_depths
            }
            for estimator in CONFIRMATORY_ESTIMATOR_ORDER
        },
        "sign_agreement_by_estimator": {
            estimator: _sign_agreement_record(shared_states, estimator)
            for estimator in CONFIRMATORY_ESTIMATOR_ORDER
        },
        "pivotal_action_detection": {
            estimator: _pivotal_action_detection_record(shared_states, estimator)
            for estimator in CONFIRMATORY_ESTIMATOR_ORDER
        },
        "within_state_bootstrap": _bootstrap_record(within_state_bootstrap),
        "cross_state_bootstrap": _bootstrap_record(cross_state_bootstrap),
        "primary_gate": primary_gate,
        "secondary_gates": secondary_gates,
        "benchmark_b_design_replication": benchmark_b_design_replication,
    }


def _fidelity_at_depth(
    credit_states: Sequence[SelectedCreditState],
    estimator: str,
    depth: int,
) -> float | None:
    states_at_depth = tuple(state for state in credit_states if state.depth == depth)
    if not states_at_depth:
        return None
    return within_state_rank_fidelity(states_at_depth, estimator)


def _sign_agreement_record(
    credit_states: Sequence[SelectedCreditState],
    estimator: str,
) -> dict[str, object]:
    agreement = sign_agreement(credit_states, estimator)
    return {
        "agreeing_action_count": agreement.agreeing_action_count,
        "scored_action_count": agreement.scored_action_count,
        "agreement_rate": agreement.agreement_rate,
    }


def run_confirmatory_benchmark(
    args: argparse.Namespace,
    *,
    scorer: Any | None = None,
) -> dict[str, object]:
    """Score, sample, and aggregate one confirmatory or horizon run.

    Returns the aggregate artifact, or the progress record when the scoring
    deadline stopped the run before every problem was checkpointed.

    Steps:
    1. Select problems and load the scorer only if a checkpoint is missing.
    2. For each problem, reuse its checkpoint or score it, unless the deadline
       would be crossed; write the policy table before drawing any rollout.
    3. Draw shared-parent and per-action rollout pools at the informative
       depths and persist them in the checkpoint.
    4. Once every problem is checkpointed, aggregate and write the reports.
    """
    run_started_at = time.monotonic()
    output_directory = args.output
    output_directory.mkdir(parents=True, exist_ok=True)
    selection_depths = informative_selection_depths(args.number_count)

    # Step 1: select problems; load the model only when it is needed.
    selected_problems = _select_problems(args)
    checkpoints = [
        phase3_problem_artifact_path(output_directory, problem.canonical_hash)
        for problem in selected_problems
    ]
    if any(not checkpoint.exists() for checkpoint in checkpoints) and scorer is None:
        from inference.huggingface_allowed_action_scorer import (
            HuggingFaceAllowedActionScorer,
        )

        scorer = HuggingFaceAllowedActionScorer.load(
            args.model, device=args.device, temperature=args.temperature
        )
    scorer_metadata = _scorer_metadata(scorer) if scorer is not None else None
    manifest = _load_or_create_run_manifest(output_directory, args, scorer_metadata)

    all_state_samples: list[StratifiedStateSample] = []
    problem_summaries: list[dict[str, object]] = []
    scored_this_run_states = 0
    scored_this_run_seconds = 0.0
    for problem_index, (selected_problem, checkpoint_path) in enumerate(
        zip(selected_problems, checkpoints, strict=True)
    ):
        reasoning_dag = build_reasoning_dag(selected_problem.state)
        nonterminal_state_count = sum(
            not is_terminal(state) for state in reasoning_dag.topological_order()
        )
        # Step 2: reuse a checkpoint, or score the problem if time allows.
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text())
            _validate_stratified_checkpoint(
                checkpoint, selected_problem, manifest, reasoning_dag
            )
            policy_table = _deserialize_menu_averaged_policy(
                checkpoint.get("menu_averaged_policy"), reasoning_dag
            )
        else:
            assert scorer is not None
            state_scorings = nonterminal_state_count * len(PHASE2_MENU_ORDERING_IDS)
            if args.scoring_deadline_seconds is not None:
                state_scorings_per_second = (
                    scored_this_run_states / scored_this_run_seconds
                    if scored_this_run_seconds > 0.0
                    else MEASURED_STATE_SCORINGS_PER_SECOND
                )
                projected_finish = (
                    time.monotonic()
                    - run_started_at
                    + state_scorings / state_scorings_per_second
                )
                if projected_finish > args.scoring_deadline_seconds:
                    if (
                        state_scorings / state_scorings_per_second
                        > args.scoring_deadline_seconds
                    ):
                        raise ValueError(
                            f"Problem {selected_problem.canonical_hash} cannot "
                            "finish scoring before the deadline"
                        )
                    return _write_progress(
                        output_directory,
                        status="incomplete",
                        completed_hashes=[
                            problem.canonical_hash
                            for problem in selected_problems[:problem_index]
                        ],
                        remaining_hashes=[
                            problem.canonical_hash
                            for problem in selected_problems[problem_index:]
                        ],
                    )
            policy_table, scoring_duration_seconds = score_menu_averaged_policy_table(
                scorer, reasoning_dag, batch_size=args.batch_size
            )
            scored_this_run_states += state_scorings
            scored_this_run_seconds += scoring_duration_seconds
            checkpoint = {
                "checkpoint_configuration": manifest["checkpoint_configuration"],
                "scorer_metadata": manifest["scorer_metadata"],
                "canonical_hash": selected_problem.canonical_hash,
                "root": serialize_state(selected_problem.state),
                "node_count": reasoning_dag.node_count,
                "nonterminal_state_count": nonterminal_state_count,
                "scoring_duration_seconds": scoring_duration_seconds,
                "menu_averaged_policy": _serialize_menu_averaged_policy(policy_table),
            }
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(checkpoint, indent=2, sort_keys=True) + "\n")

        # Step 3: draw rollout pools only after the policy table is saved.
        evaluator = FloatPolicyEvaluator(_MenuAveragedActionPolicy(policy_table), reasoning_dag)
        state_samples = sample_stratified_state_samples(
            selected_problem, args, reasoning_dag, evaluator, depths=selection_depths
        )
        checkpoint["selection"] = {
            "depths": list(selection_depths),
            "selected_credit_states": _serialize_stratified_state_samples(state_samples),
        }
        checkpoint_text = json.dumps(checkpoint, indent=2, sort_keys=True) + "\n"
        if checkpoint_path.read_text() != checkpoint_text:
            checkpoint_path.write_text(checkpoint_text)
        all_state_samples.extend(state_samples)
        problem_summaries.append(
            {
                "canonical_hash": selected_problem.canonical_hash,
                "checkpoint_path": str(checkpoint_path.relative_to(output_directory)),
                "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "node_count": checkpoint["node_count"],
                "nonterminal_state_count": nonterminal_state_count,
                "scoring_duration_seconds": checkpoint["scoring_duration_seconds"],
            }
        )

    # Step 4: aggregate only a complete run.
    total_scoring_seconds = sum(
        float(summary["scoring_duration_seconds"]) for summary in problem_summaries
    )
    total_state_scorings = len(PHASE2_MENU_ORDERING_IDS) * sum(
        int(summary["nonterminal_state_count"]) for summary in problem_summaries
    )
    artifact = {
        "artifact_version": "1.0",
        "status": "completed",
        "benchmark": "confirmatory",
        "primary_baseline": "shared parent rollout pool per state (predeclared)",
        "decision_scope": decision_scope(args),
        "number_count": args.number_count,
        "problem_selection": {
            "problem_offset": args.problem_offset,
            "problem_count": len(selected_problems),
            "explicit_canonical_hashes": list(args.canonical_hash),
        },
        "seed": args.seed,
        "bootstrap_seed": args.bootstrap_seed,
        "throughput": {
            "state_scoring_count": total_state_scorings,
            "scoring_seconds": total_scoring_seconds,
            "state_scorings_per_second": (
                total_state_scorings / total_scoring_seconds
                if total_scoring_seconds > 0.0
                else None
            ),
        },
        **summarize_confirmatory_samples(
            all_state_samples,
            selection_depths=selection_depths,
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed,
        ),
        "problems": problem_summaries,
    }
    (output_directory / CONFIRMATORY_SUMMARY_NAME).write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n"
    )
    compact_summary = {
        **artifact,
        "within_state_bootstrap": _without_draws(artifact["within_state_bootstrap"]),
        "cross_state_bootstrap": _without_draws(artifact["cross_state_bootstrap"]),
    }
    (output_directory / CONFIRMATORY_COMPACT_SUMMARY_NAME).write_text(
        json.dumps(compact_summary, indent=2, sort_keys=True) + "\n"
    )
    _write_confirmatory_report(artifact, output_directory)
    _write_confirmatory_plots(artifact, output_directory)
    _write_progress(
        output_directory,
        status="completed",
        completed_hashes=[problem.canonical_hash for problem in selected_problems],
        remaining_hashes=[],
    )
    return artifact


def _without_draws(bootstrap_record: object) -> dict[str, object]:
    assert isinstance(bootstrap_record, dict)
    return {key: value for key, value in bootstrap_record.items() if key != "by_estimator"}


def confirmatory_estimator_label(estimator: str) -> str:
    """Render a short plain-language label, including the child average."""
    if estimator == CHILD_AVERAGE_ESTIMATOR:
        return "After-only ×16"
    return phase3_estimator_plot_label(estimator)


def _fidelity_lines(fidelity_by_estimator: Mapping[str, float | None]) -> str:
    return "\n".join(
        f"- {confirmatory_estimator_label(estimator)}: "
        + ("unavailable" if value is None else f"{value:.3f}")
        for estimator, value in fidelity_by_estimator.items()
    )


def _gate_line(label: str, gate: Mapping[str, object]) -> str:
    return (
        f"- {label}: **{gate['decision']}**, typical improvement "
        f"{gate['median_fidelity_improvement']:.3f}, won "
        f"{gate['bootstrap_support']:.1%} of resampled trials"
    )


def _write_confirmatory_report(
    artifact: Mapping[str, Any],
    output_directory: Path,
) -> None:
    """Write a plain-language report beside the canonical JSON."""
    secondary = artifact["secondary_gates"]
    replication = artifact["benchmark_b_design_replication"]
    sign_lines = "\n".join(
        f"- {confirmatory_estimator_label(estimator)}: "
        + (
            "no scored move"
            if record["agreement_rate"] is None
            else f"{record['agreeing_action_count']}/{record['scored_action_count']}"
            f" ({record['agreement_rate']:.1%})"
        )
        for estimator, record in artifact["sign_agreement_by_estimator"].items()
    )
    throughput = artifact["throughput"]["state_scorings_per_second"]
    (output_directory / CONFIRMATORY_REPORT_NAME).write_text(
        f"# Phase 3 confirmatory benchmark: {artifact['number_count']} numbers\n\n"
        f"Scope: **{artifact['decision_scope']}**, "
        f"{artifact['problem_selection']['problem_count']} problem(s)<br>\n"
        f"Official result: **{artifact['primary_gate']['decision']}**\n\n"
        "## How to read this report\n\n"
        "- **One rollout** scores a move with one simulated game after taking it.\n"
        "- **Before/after ×K** averages K games after the move and subtracts the\n"
        "  average of K games from the position before it. Every move at a\n"
        "  position shares the same before-games.\n"
        "- **After-only ×16** averages 16 games after the move and subtracts\n"
        "  nothing. It isolates what the before-games add.\n"
        "- **Ranking within a position** asks whether a method orders the moves\n"
        "  at one position correctly. A shared before-estimate cannot change this\n"
        "  order, so Before/after ×16 and After-only ×16 always tie here.\n"
        "- **Ranking across positions** pools every move from every position.\n"
        "  Only here can the before-estimate help, by putting moves from easy\n"
        "  and hard positions on one scale.\n\n"
        "## Official decision check (ranking within a position)\n"
        + _gate_line("Before/after ×16 vs one rollout", artifact["primary_gate"])
        + "\n- Required: improvement of at least 0.100 and wins in at least 80.0%\n\n"
        "## Predeclared secondary checks (ranking across positions)\n"
        + _gate_line("Before/after ×16 vs After-only ×16", secondary["baseline_value"])
        + "\n"
        + _gate_line("Before/after ×16 vs one rollout", secondary["cross_state_capability"])
        + "\n\nThese never override the official result.\n\n"
        "## Ranking accuracy within a position\n"
        f"{_fidelity_lines(artifact['within_state_fidelity_by_estimator'])}\n\n"
        "## Ranking accuracy across positions\n"
        f"{_fidelity_lines(artifact['cross_state_fidelity_by_estimator'])}\n\n"
        "## How often the score has the right sign\n\n"
        "Counts moves that truly help or hurt, and asks whether the method's\n"
        "average score points the same way.\n\n"
        f"{sign_lines}\n\n"
        "## Benchmark B's original design on these problems\n\n"
        "A separate before-estimate per move, as Benchmark B predeclared:\n"
        + _gate_line("Before/after ×16 vs one rollout", replication["gate"])
        + "\n\n## Compute\n\n"
        + (
            "- Scoring throughput: unavailable\n"
            if throughput is None
            else f"- Scoring throughput: {throughput:.2f} state scorings per second\n"
        )
    )


def _write_confirmatory_plots(
    artifact: Mapping[str, Any],
    output_directory: Path,
) -> None:
    """Render dependency-free SVG plots from aggregate values."""
    plot_directory = output_directory / "plots"
    plot_directory.mkdir(parents=True, exist_ok=True)
    for file_name, title, key in (
        (
            "within_state_fidelity.svg",
            "How accurately each method ranks moves within a position",
            "within_state_fidelity_by_estimator",
        ),
        (
            "cross_state_fidelity.svg",
            "How accurately each method ranks moves across positions",
            "cross_state_fidelity_by_estimator",
        ),
    ):
        fidelity_by_estimator = artifact[key]
        _write_svg_plot(
            plot_directory / file_name,
            title,
            [confirmatory_estimator_label(estimator) for estimator in fidelity_by_estimator],
            [float(value or 0.0) for value in fidelity_by_estimator.values()],
        )
    k16_by_depth = artifact["within_state_fidelity_by_estimator_and_depth"]["mc_reset_k16"]
    _write_svg_plot(
        plot_directory / "fidelity_by_depth.svg",
        "Before/after ×16 accuracy at each decision step",
        [f"Decision {int(depth) + 1}" for depth in k16_by_depth],
        [float(value or 0.0) for value in k16_by_depth.values()],
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Run one confirmatory or horizon benchmark invocation."""
    args = build_arg_parser().parse_args(argv)
    if args.problem_count is not None and args.problem_count < 1:
        raise ValueError("--problem-count must be at least one")
    if args.estimator_pool_size < 16:
        raise ValueError("--estimator-pool-size must be at least 16 for K=16")
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be at least one")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least one")
    if args.temperature <= 0.0:
        raise ValueError("--temperature must be positive")
    result = run_confirmatory_benchmark(args)
    if result["status"] == "completed":
        print(f"Wrote {args.output / CONFIRMATORY_SUMMARY_NAME}")
    else:
        print(
            f"Stopped at the scoring deadline with {result['remaining_problem_count']} "
            f"problem(s) remaining; rerun to resume from {args.output}"
        )


if __name__ == "__main__":
    main()
