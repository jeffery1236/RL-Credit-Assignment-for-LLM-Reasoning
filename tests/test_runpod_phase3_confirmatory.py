"""Tests for the Phase 3 confirmatory RunPod launcher."""

import json
import os
import subprocess
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPOSITORY_ROOT / "scripts/runpod_phase3_confirmatory.sh"
PINNED_IMAGE = "registry.example/research@sha256:" + "a" * 64


def _launch(action_arguments, environment, *, cwd=REPOSITORY_ROOT):
    return subprocess.run(
        [str(LAUNCHER), *action_arguments],
        env={**os.environ, **environment},
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _fake_helper(tmp_path, study_directory):
    """Record the helper's arguments and stage a completed study subtree."""
    helper = tmp_path / "fake_helper.sh"
    helper.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$@" > "{tmp_path}/helper-args.txt"
staging="$3"
mkdir -p "$staging/confirmatory/{study_directory}" "$staging/confirmatory/unrelated"
echo '{{"status": "incomplete", "remaining_problem_count": 2}}' \\
  > "$staging/confirmatory/{study_directory}/run_progress.json"
"""
    )
    helper.chmod(0o755)
    return helper


def test_preflight_refuses_a_projection_over_the_study_ceiling():
    refused = _launch(
        ["preflight", "--projected-hours", "6", "--hourly-rate-usd", "1"],
        {"STUDY": "four-number"},
    )
    accepted = _launch(
        ["preflight", "--projected-hours", "6", "--hourly-rate-usd", "0.24"],
        {"STUDY": "five-number-pilot"},
    )

    assert refused.returncode == 2
    assert "projected cost: $6.00 exceeds $5" in refused.stderr
    assert accepted.returncode == 0
    assert "No Pod was launched" in accepted.stdout


def test_an_unknown_study_is_refused():
    completed = _launch(
        ["preflight", "--projected-hours", "1", "--hourly-rate-usd", "1"],
        {"STUDY": "seven-number"},
    )

    assert completed.returncode == 2
    assert "predeclared study" in completed.stderr


def test_six_number_canary_refuses_when_the_profile_marks_it_unrunnable(tmp_path):
    profile = tmp_path / "horizon_feasibility.json"
    profile.write_text(
        json.dumps(
            {"six_number_canary": {"is_runnable": False, "reason": "too slow"}}
        )
    )

    completed = _launch(
        ["preflight", "--projected-hours", "1", "--hourly-rate-usd", "0.24"],
        {"STUDY": "six-number-canary", "FEASIBILITY_PROFILE": str(profile)},
    )

    assert completed.returncode == 2
    assert "too slow" in completed.stderr


@pytest.mark.parametrize(
    ("study", "study_directory", "expected_selection"),
    [
        (
            "four-number",
            "four-number",
            ["--number-count", "4", "--problem-offset", "50", "--problem-count", "50"],
        ),
        ("five-number-wedge", "five-number", ["--number-count", "5", "--problem-count", "20"]),
    ],
)
def test_run_passes_the_predeclared_selection_and_promotes_only_its_subtree(
    tmp_path, study, study_directory, expected_selection
):
    state_directory = tmp_path / "runpod-state"
    state_directory.mkdir()
    (state_directory / "image-digest.txt").write_text(PINNED_IMAGE + "\n")
    confirmatory_root = tmp_path / "confirmatory-root"
    stale_file = confirmatory_root / study_directory / "stale.json"
    stale_file.parent.mkdir(parents=True)
    stale_file.write_text("{}")

    completed = _launch(
        ["run"],
        {
            "STUDY": study,
            "HELPER": str(_fake_helper(tmp_path, study_directory)),
            "NETWORK_VOLUME_ID": "volume",
            "PROJECTED_HOURS": "1",
            "HOURLY_RATE_USD": "0.24",
            "RUNPOD_MAX_HOURS": "6",
            "RUNPOD_STATE_DIR": str(state_directory),
            "CONFIRMATORY_ROOT": str(confirmatory_root),
        },
    )

    assert completed.returncode == 0, completed.stderr
    helper_arguments = (tmp_path / "helper-args.txt").read_text().splitlines()
    command = helper_arguments[helper_arguments.index("--") + 1 :]
    selection_start = command.index("--number-count")
    assert command[selection_start : selection_start + len(expected_selection)] == (
        expected_selection
    )
    # Six hours minus the 45-minute shutdown margin.
    assert command[command.index("--scoring-deadline-seconds") + 1] == "18900"
    assert command[command.index("--output") + 1] == (
        f"/workspace/results/confirmatory/{study_directory}"
    )
    assert {path.name for path in confirmatory_root.iterdir()} == {study_directory}
    assert not stale_file.exists()
    assert "INCOMPLETE: 2 problem(s) remaining." in completed.stdout


def test_promote_refuses_a_staged_symbolic_link(tmp_path):
    staged = tmp_path / "staging" / "confirmatory" / "four-number"
    staged.mkdir(parents=True)
    (staged / "escape").symlink_to(tmp_path)

    completed = _launch(
        ["promote", str(tmp_path / "staging")],
        {"STUDY": "four-number", "CONFIRMATORY_ROOT": str(tmp_path / "root")},
    )

    assert completed.returncode == 3
    assert "symbolic link" in completed.stderr
    assert not (tmp_path / "root" / "four-number").exists()
