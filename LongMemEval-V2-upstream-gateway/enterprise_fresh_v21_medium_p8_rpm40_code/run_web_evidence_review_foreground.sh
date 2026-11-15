#!/usr/bin/env bash
set +x
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'USAGE'
Usage: run_web_evidence_review_foreground.sh RUN_DIR --output-dir OUTPUT_DIR [options]

Run Web B1 evidence review in the foreground, using saved retrieval and answers.
The output must be separate from the source. Reuse existing results only with --resume.

Options (forwarded to evaluation/review_web_evidence.py):
  --output-dir PATH              Required output directory
  --selection {all,auto}         Default: all
  --sample-size NUMBER           Optional development sample size
  --sample-seed SEED             Default: 20260916
  --reader-model MODEL           Override the saved Reader model
  --max-completion-tokens NUMBER Override the completion budget
  --concurrency NUMBER           Default: 1
  --question-timeout SECONDS     Default: 300
  --request-timeout SECONDS      Default: 180
  --transport-attempts NUMBER    Default: 2
  --compare-review-dir PATH      Compare with an earlier saved review
  --resume                      Resume matching saved checkpoints
  --dry-run                     Inspect the plan without credentials or API calls
  -h, --help                    Show this help without loading credentials

Credentials: KEYS_FILE, or keys_pool/set_keys.sh next to this launcher.
Example:
  bash run_web_evidence_review_foreground.sh 'runs/web source' --output-dir 'runs/web_b1' --dry-run
USAGE
}

fail() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 2
}

if [[ $# -eq 0 ]]; then
  printf 'ERROR: RUN_DIR and --output-dir are required.\n\n' >&2
  usage >&2
  exit 2
fi

# Parse only the launcher contract. Keep the original array unchanged so that
# paths, whitespace and shell metacharacters reach Python literally.
REVIEW_ARGS=("$@")
SOURCE_ARG=""
OUTPUT_ARG=""
DRY_RUN=0
RESUME=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --output-dir)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail '--output-dir requires a path'
      OUTPUT_ARG="$2"
      shift 2
      ;;
    --output-dir=*)
      OUTPUT_ARG="${1#*=}"
      [[ -n "$OUTPUT_ARG" ]] || fail '--output-dir requires a path'
      shift
      ;;
    --selection|--sample-size|--sample-seed|--reader-model|--max-completion-tokens|--concurrency|--question-timeout|--request-timeout|--transport-attempts|--compare-review-dir)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires a value"
      shift 2
      ;;
    --selection=*|--sample-size=*|--sample-seed=*|--reader-model=*|--max-completion-tokens=*|--concurrency=*|--question-timeout=*|--request-timeout=*|--transport-attempts=*|--compare-review-dir=*)
      [[ -n "${1#*=}" ]] || fail "${1%%=*} requires a value"
      shift
      ;;
    --)
      shift
      [[ $# -eq 1 && -z "$SOURCE_ARG" ]] || fail 'expected one RUN_DIR positional argument'
      SOURCE_ARG="$1"
      shift
      ;;
    -*)
      fail "unknown option: $1 (use --help)"
      ;;
    *)
      [[ -z "$SOURCE_ARG" ]] || fail 'expected one RUN_DIR positional argument'
      SOURCE_ARG="$1"
      shift
      ;;
  esac
done
[[ -n "$SOURCE_ARG" ]] || fail 'RUN_DIR is required (use --help)'
[[ -n "$OUTPUT_ARG" ]] || fail '--output-dir is required (use --help)'

# A preview does not write output. For a live run, reject accidental reuse
# before executing a credential bootstrap. The Python driver also validates
# the output identity and resume fingerprint before writing any checkpoints.
if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ -e "$OUTPUT_ARG" && ! -d "$OUTPUT_ARG" ]]; then
    fail 'the output path exists and is not a directory'
  fi
  if [[ "$RESUME" -eq 0 && -d "$OUTPUT_ARG" ]]; then
    shopt -s nullglob dotglob
    OUTPUT_ENTRIES=("$OUTPUT_ARG"/*)
    shopt -u nullglob dotglob
    [[ ${#OUTPUT_ENTRIES[@]} -eq 0 ]] || fail 'output directory is not empty; use --resume or a new output directory'
  fi
  KEYS_FILE=${KEYS_FILE:-"$ROOT/keys_pool/set_keys.sh"}
  [[ -f "$KEYS_FILE" ]] || fail "missing key bootstrap file: $KEYS_FILE"
  if ! source "$KEYS_FILE" >/dev/null 2>&1; then
    set +x
    fail 'failed to load key bootstrap file'
  fi
fi

set +x
export READER_API_KEYS=${READER_API_KEYS:-${OPENAI_API_KEYS:-}}
export READER_API_KEY=${READER_API_KEY:-${OPENAI_API_KEY:-}}
export EVALUATOR_API_KEYS=${EVALUATOR_API_KEYS:-${OPENAI_API_KEYS:-}}
export EVALUATOR_API_KEY=${EVALUATOR_API_KEY:-${OPENAI_API_KEY:-}}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec python3 "$ROOT/evaluation/review_web_evidence.py" "${REVIEW_ARGS[@]}"
