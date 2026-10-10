#!/usr/bin/env bash
set -euo pipefail

# Launches one predeclared Phase 3 confirmatory or horizon study on RunPod.
# The generic helper untars the Pod's whole results directory, which on the
# shared network volume also holds earlier benchmarks' output, so downloads
# land in an isolated staging directory and only this study's subtree is
# promoted. Benchmark A's manifest is verified on both sides of every launch.

ACTION="${1:-}"
if [[ -n "$ACTION" ]]; then
  shift
fi

STUDY="${STUDY:-}"
RUN_NAME="${RUN_NAME:-phase3-confirmatory-${STUDY}}"
CONFIRMATORY_ROOT="${CONFIRMATORY_ROOT:-artifacts/phase3/credit-estimator-confirmatory/qwen3.5-4b}"
FEASIBILITY_PROFILE="${FEASIBILITY_PROFILE:-$CONFIRMATORY_ROOT/horizon_feasibility.json}"
PROJECTED_HOURS="${PROJECTED_HOURS:-}"
HOURLY_RATE_USD="${HOURLY_RATE_USD:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HELPER="${HELPER:-$SCRIPT_DIR/runpod_experiment.sh}"
PILOT_LAUNCHER="$SCRIPT_DIR/runpod_phase3_credit_estimator_pilot.sh"
RUNPOD_MAX_HOURS="${RUNPOD_MAX_HOURS:-6}"
RUNPOD_STATE_DIR="${RUNPOD_STATE_DIR:-.runpod}"
STAGING_ROOT="${STAGING_ROOT:-$RUNPOD_STATE_DIR/phase3-confirmatory-staging}"
PINNED_IMAGE_FILE="${PINNED_IMAGE_FILE:-$RUNPOD_STATE_DIR/image-digest.txt}"
# Time reserved after scoring for rollouts, bootstrap, archiving, and download
# before the Pod's hard termination.
SHUTDOWN_MARGIN_SECONDS=2700

usage() {
  cat >&2 <<'EOF'
Usage:
  STUDY=NAME scripts/runpod_phase3_confirmatory.sh preflight \
    --projected-hours HOURS --hourly-rate-usd USD
  STUDY=NAME PROJECTED_HOURS=HOURS HOURLY_RATE_USD=USD \
    scripts/runpod_phase3_confirmatory.sh run
  STUDY=NAME scripts/runpod_phase3_confirmatory.sh promote STAGING_DIRECTORY

STUDY is one of: four-number, five-number-canary, five-number-wedge,
five-number-pilot, six-number-canary. Each maps to its predeclared problem
selection and cost ceiling; the three five-number studies share one output
directory so nested prefixes reuse completed problems.

`run` requires NETWORK_VOLUME_ID so checkpoints persist across Pods. A run
that reaches its scoring deadline exits cleanly as incomplete; launch it again
to resume.
EOF
}

# Sets STUDY_DIRECTORY, STUDY_CEILING_USD, and STUDY_ARGUMENTS.
configure_study() {
  case "$STUDY" in
    four-number)
      STUDY_DIRECTORY="four-number"
      STUDY_CEILING_USD=5
      STUDY_ARGUMENTS=(--number-count 4 --problem-offset 50 --problem-count 50)
      ;;
    five-number-canary|five-number-wedge|five-number-pilot)
      local prefix_size
      case "$STUDY" in
        five-number-canary) prefix_size=5 ;;
        five-number-wedge) prefix_size=20 ;;
        five-number-pilot) prefix_size=50 ;;
      esac
      STUDY_DIRECTORY="five-number"
      STUDY_CEILING_USD=10
      STUDY_ARGUMENTS=(--number-count 5 --problem-count "$prefix_size")
      ;;
    six-number-canary)
      local canary_hash
      canary_hash="$(six_number_canary_hash)"
      STUDY_DIRECTORY="six-number-canary"
      STUDY_CEILING_USD=5
      STUDY_ARGUMENTS=(--number-count 6 --canonical-hash "$canary_hash")
      ;;
    *)
      echo "STUDY must name a predeclared study, got '$STUDY'." >&2
      usage
      exit 2
      ;;
  esac
}

# The canary is whatever the committed model-free profile selected; it is
# never chosen by hand.
six_number_canary_hash() {
  if [[ ! -f "$FEASIBILITY_PROFILE" ]]; then
    echo "Refusing six-number canary: $FEASIBILITY_PROFILE is missing." >&2
    exit 2
  fi
  python3 - "$FEASIBILITY_PROFILE" <<'EOF'
import json
import sys

canary = json.load(open(sys.argv[1])).get("six_number_canary", {})
if not canary.get("is_runnable"):
    print(f"Refusing six-number canary: {canary.get('reason', 'not profiled')}.", file=sys.stderr)
    sys.exit(2)
print(canary["canonical_hash"])
EOF
}

parse_projection_arguments() {
  while [[ "$#" -gt 0 ]]; do
    case "$1" in
      --projected-hours) PROJECTED_HOURS="$2"; shift 2 ;;
      --hourly-rate-usd) HOURLY_RATE_USD="$2"; shift 2 ;;
      *) echo "Unknown preflight argument: $1" >&2; usage; exit 2 ;;
    esac
  done
  if [[ ! "$PROJECTED_HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]] \
    || [[ ! "$HOURLY_RATE_USD" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Projected hours and hourly rate must be positive numbers." >&2
    exit 2
  fi
}

check_projected_cost() {
  parse_projection_arguments "$@"
  local projected_cost
  projected_cost="$(awk "BEGIN { printf \"%.2f\", $PROJECTED_HOURS * $HOURLY_RATE_USD }")"
  if awk "BEGIN { exit !($projected_cost > $STUDY_CEILING_USD) }"; then
    echo "Refusing $STUDY: projected cost: \$$projected_cost exceeds \$$STUDY_CEILING_USD." >&2
    exit 2
  fi
  echo "$STUDY projected cost: \$$projected_cost (ceiling \$$STUDY_CEILING_USD)."
}

validate_immutable_image_reference() {
  local image_reference=""
  if [[ -n "${IMAGE:-}" ]]; then
    image_reference="$IMAGE"
  elif [[ -s "$PINNED_IMAGE_FILE" ]]; then
    image_reference="$(tr -d '[:space:]' <"$PINNED_IMAGE_FILE")"
  fi
  if [[ ! "$image_reference" =~ ^[^[:space:]@]+@sha256:[[:xdigit:]]{64}$ ]]; then
    echo "Refusing $STUDY run: an immutable image digest is required." >&2
    exit 2
  fi
}

verify_benchmark_a() {
  "$PILOT_LAUNCHER" verify-benchmark-a
}

# Copying over the destination would leave files from an earlier run that this
# one no longer produces, so the staged subtree replaces the destination whole.
promote_study_subtree() {
  local staging_directory="$1"
  local source_subtree="$staging_directory/confirmatory/$STUDY_DIRECTORY"
  local destination="$CONFIRMATORY_ROOT/$STUDY_DIRECTORY"
  if [[ ! -d "$source_subtree" ]]; then
    echo "Refusing to promote: $source_subtree is missing." >&2
    exit 3
  fi
  # A downloaded archive is untrusted input; a symlink inside it would let a
  # later write land outside the destination.
  if [[ -n "$(find "$source_subtree" -type l -print -quit)" ]]; then
    echo "Refusing to promote: $source_subtree contains a symbolic link." >&2
    exit 3
  fi
  local incoming="$destination.incoming.$$"
  local replaced="$destination.replaced.$$"
  rm -rf "${incoming:?}" "${replaced:?}"
  mkdir -p "$(dirname "$destination")"
  cp -R "$source_subtree" "$incoming"
  if [[ -e "$destination" ]]; then
    mv "$destination" "$replaced"
  fi
  if ! mv "$incoming" "$destination"; then
    if [[ -e "$replaced" ]]; then
      mv "$replaced" "$destination"
    fi
    echo "Refusing to promote: could not move $incoming into $destination." >&2
    exit 3
  fi
  rm -rf "${replaced:?}"
  verify_benchmark_a
  echo "Promoted $source_subtree to $destination."
  if [[ -f "$destination/run_progress.json" ]]; then
    python3 - "$destination/run_progress.json" <<'EOF'
import json
import sys

progress = json.load(open(sys.argv[1]))
status = progress["status"].upper()
print(f"{status}: {progress['remaining_problem_count']} problem(s) remaining.")
EOF
  fi
}

run() {
  check_projected_cost
  if [[ -z "${NETWORK_VOLUME_ID:-}" ]]; then
    echo "NETWORK_VOLUME_ID is required to persist checkpoints across Pods." >&2
    exit 2
  fi
  if [[ ! "$RUNPOD_MAX_HOURS" =~ ^[1-6]$ ]]; then
    echo "RUNPOD_MAX_HOURS must be a whole number between 1 and 6." >&2
    exit 2
  fi
  validate_immutable_image_reference
  verify_benchmark_a

  local staging_directory="$STAGING_ROOT/$RUN_NAME"
  local scoring_deadline_seconds=$((RUNPOD_MAX_HOURS * 3600 - SHUTDOWN_MARGIN_SECONDS))
  rm -rf "${staging_directory:?}"
  mkdir -p "$staging_directory"

  export PINNED_IMAGE_FILE RUNPOD_MAX_HOURS RUNPOD_STATE_DIR
  local helper_status
  set +e
  "$HELPER" run "$RUN_NAME" "$staging_directory" -- \
    python -m experiments.benchmark_credit_estimator_confirmatory \
    --validation-dataset data/v1/validation.jsonl \
    --output "/workspace/results/confirmatory/$STUDY_DIRECTORY" \
    "${STUDY_ARGUMENTS[@]}" \
    --model Qwen/Qwen3.5-4B \
    --device cuda \
    --batch-size 1 \
    --scoring-deadline-seconds "$scoring_deadline_seconds"
  helper_status=$?
  set -e
  if [[ "$helper_status" -ne 0 ]]; then
    verify_benchmark_a
    echo "$STUDY run failed with status $helper_status; staged output remains in $staging_directory." >&2
    exit "$helper_status"
  fi
  promote_study_subtree "$staging_directory"
}

case "$ACTION" in
  preflight)
    configure_study
    check_projected_cost "$@"
    echo "No Pod was launched."
    ;;
  run)
    if [[ "$#" -ne 0 ]]; then usage; exit 2; fi
    configure_study
    run
    ;;
  promote)
    if [[ "$#" -ne 1 ]]; then usage; exit 2; fi
    configure_study
    promote_study_subtree "$1"
    ;;
  -h|--help|help|"")
    usage
    ;;
  *)
    echo "Unknown action: $ACTION" >&2
    usage
    exit 2
    ;;
esac
