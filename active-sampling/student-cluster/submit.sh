#!/usr/bin/env bash
# Submit a 25-step llama.cpp CUDA active-sampling Slurm job on the ETH student cluster.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

DEVICE=""
WEIGHTS_URL=""
GGUF_URL=""
S3_BASE_URL="${S3_BASE_URL:-}"
GGUF_NAME="${GGUF_NAME:-qwen2.5-3b-instruct-q4_k_m.gguf}"
STEPS=25
INITIAL=2
SEED=0
MODEL="${MODEL:-}"
ACCOUNT="${ACCOUNT:-dphpc}"
TIME_LIMIT=""
OUTPUT_DIR=""
DRY_RUN=false

usage() {
    cat <<'EOF'
Usage:
  submit.sh --device <1080ti|2080ti|5060ti|gb10> --weights-url <URL> --gguf-url <URL> [options]
  submit.sh <device> <weights_url> <gguf_url> [options]

Required:
  --device DEV         CUDA device type: 1080ti, 2080ti, 5060ti, or gb10
  --weights-url URL    Public no-auth S3 HTTP(S) URL to the .tar.gz weights bundle
  --gguf-url URL       Public no-auth S3 HTTP(S) URL to qwen2.5-3b-instruct-q4_k_m.gguf
                       (or pass --s3-base-url https://... to use <base>/qwen2.5-3b-instruct-q4_k_m.gguf)

Options:
  --s3-base-url URL    Base S3 URL used if --gguf-url is omitted
  --steps N            Active-sampling steps (default: 25)
  --initial N          Initial builds before local model takes over (default: 2)
  --seed N             Random seed (default: 0)
  --model NAME         Local active-sampling model (default: from weights config.json, typically gaussian-process)
  --account NAME       Slurm account (default: $ACCOUNT or dphpc)
  --time HH:MM:SS      Slurm time limit (default: 06:00:00 for gb10, 24:00:00 otherwise)
  --output-dir DIR     Results folder (default: /scratch/users/$USER/active-sampling/results/<device>)
  --dry-run            Print the sbatch command without submitting
  -h, --help           Show this help
EOF
}

die() {
    echo "submit.sh: $*" >&2
    exit 2
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)
            DEVICE=${2:?--device requires a value}
            shift 2
            ;;
        --weights-url)
            WEIGHTS_URL=${2:?--weights-url requires a URL}
            shift 2
            ;;
        --gguf-url)
            GGUF_URL=${2:?--gguf-url requires a URL}
            shift 2
            ;;
        --s3-base-url)
            S3_BASE_URL=${2:?--s3-base-url requires a URL}
            shift 2
            ;;
        --steps)
            STEPS=${2:?--steps requires an integer}
            shift 2
            ;;
        --initial)
            INITIAL=${2:?--initial requires an integer}
            shift 2
            ;;
        --seed)
            SEED=${2:?--seed requires an integer}
            shift 2
            ;;
        --model)
            MODEL=${2:?--model requires a value}
            shift 2
            ;;
        --account)
            ACCOUNT=${2:?--account requires a value}
            shift 2
            ;;
        --time)
            TIME_LIMIT=${2:?--time requires HH:MM:SS}
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR=${2:?--output-dir requires a path}
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            die "unknown option: $1"
            ;;
        *)
            POSITIONAL+=("$1")
            shift
            ;;
    esac
done

if [[ ${#POSITIONAL[@]} -ge 1 && -z "$DEVICE" ]]; then
    DEVICE="${POSITIONAL[0]}"
fi
if [[ ${#POSITIONAL[@]} -ge 2 && -z "$WEIGHTS_URL" ]]; then
    WEIGHTS_URL="${POSITIONAL[1]}"
fi
if [[ ${#POSITIONAL[@]} -ge 3 && -z "$GGUF_URL" ]]; then
    GGUF_URL="${POSITIONAL[2]}"
fi
if [[ ${#POSITIONAL[@]} -gt 3 ]]; then
    die "unexpected extra positional arguments: ${POSITIONAL[*]:3}"
fi

if [[ -z "$GGUF_URL" && -n "$S3_BASE_URL" ]]; then
    GGUF_URL="${S3_BASE_URL%/}/${GGUF_NAME}"
fi

case "$DEVICE" in
    1080ti|2080ti|5060ti|gb10) ;;
    "")
        die "missing --device (expected 1080ti, 2080ti, 5060ti, or gb10)"
        ;;
    *)
        die "invalid --device '$DEVICE' (expected 1080ti, 2080ti, 5060ti, or gb10)"
        ;;
esac

[[ -n "$WEIGHTS_URL" ]] || die "missing --weights-url"
[[ -n "$GGUF_URL" ]] || die "missing --gguf-url (or --s3-base-url)"
[[ "$WEIGHTS_URL" =~ ^https?:// ]] || die "--weights-url must start with http:// or https://: $WEIGHTS_URL"
[[ "$GGUF_URL" =~ ^https?:// ]] || die "--gguf-url must start with http:// or https://: $GGUF_URL"

[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || die "--steps must be a positive integer: $STEPS"
[[ "$INITIAL" =~ ^[1-9][0-9]*$ ]] || die "--initial must be a positive integer: $INITIAL"
[[ "$SEED" =~ ^-?[0-9]+$ ]] || die "--seed must be an integer: $SEED"

if [[ -n "$MODEL" ]]; then
    case "$MODEL" in
        hardware|hardware-interactions|no-hardware|no-hardware-interactions|hardware-three-way|random|random-forest|catboost|gaussian-process|kernel-ridge|support-vector|small-mlp|smac-forest|bayes-pairs|sparse-bayes|no-hardware-random-forest|no-hardware-catboost|no-hardware-gaussian-process|no-hardware-kernel-ridge|no-hardware-support-vector|no-hardware-small-mlp) ;;
        *)
            die "invalid --model '$MODEL' (must be one of ml.models.MODEL_TYPES)"
            ;;
    esac
fi

if [[ -z "$TIME_LIMIT" ]]; then
    if [[ "$DEVICE" == "gb10" ]]; then
        TIME_LIMIT="06:00:00"
    else
        TIME_LIMIT="24:00:00"
    fi
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="/scratch/users/$USER/active-sampling/results/$DEVICE"
fi

LOG_DIR="/scratch/users/$USER/active-sampling/logs"

SBATCH_CMD=(
    sbatch
    --account="$ACCOUNT"
    --gpus="${DEVICE}:1"
    --time="$TIME_LIMIT"
    --job-name="active-sampling-${DEVICE}"
    --output="$LOG_DIR/active-sampling-${DEVICE}-%j.out"
    --export="ALL,REPO_DIR=$REPO_DIR,STEPS=$STEPS,INITIAL=$INITIAL,SEED=$SEED,MODEL=$MODEL,OUTPUT_DIR=$OUTPUT_DIR"
    "$REPO_DIR/active-sampling/student-cluster/active_sampling.sbatch"
    "$DEVICE"
    "$WEIGHTS_URL"
    "$GGUF_URL"
)

if "$DRY_RUN"; then
    printf '%q ' "${SBATCH_CMD[@]}"
    echo
    exit 0
fi

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"
exec "${SBATCH_CMD[@]}"
