#!/usr/bin/env bash
# Submit a 25-step CUDA active-sampling Slurm job (llama.cpp, MILC or GROMACS) on the ETH student cluster.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

BASE_DIR="${ACTIVE_SAMPLING_BASE:-/scratch/users/$USER/active-sampling}"
APP="llama"
DEVICE=""
PRETRAINED=""
MODEL=""
WEIGHTS_DIR=""
GGUF_PATH="${GGUF_PATH:-/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf}"
STEPS=25
INITIAL=2
SEED=0
EXCLUDE_PERCENT="${PRETRAIN_EXCLUDE_PERCENT:-0}"
EXCLUDE_SEED="${PRETRAIN_EXCLUDE_SEED:-0}"
ACCOUNT="${ACCOUNT:-dphpc}"
TIME_LIMIT=""
OUTPUT_DIR=""
DRY_RUN=false

usage() {
    cat <<'EOF'
Usage:
  submit.sh [--app llama|milc|gromacs] --device <1080ti|2080ti|5060ti|gb10> --pretrained <arch|none> --model <arch> [options]
  submit.sh [--app llama|milc|gromacs] <device> <pretrained> <model> [options]

Required (no defaults):
  --device DEV         CUDA device type: 1080ti, 2080ti, 5060ti, or gb10
  --pretrained ARCH    Pretrained model architecture (none, or any ml.models.MODEL_TYPES except random)
  --model ARCH         Online active-sampling model architecture (any ml.models.MODEL_TYPES)

Options:
  --app llama|milc|gromacs
                       Application (default: llama); milc/gromacs use <base>/<app>/{weights,results}
  --steps N            Active-sampling steps (default: 25)
  --initial N          Initial builds before local model takes over (default: 2)
  --seed N             Random seed (default: 0)
  --exclude-percent PCT
                       Randomly exclude PCT% of raw pretraining runs (0-100, default: 0)
  --exclude-seed N     Random seed for --exclude-percent (default: 0)
  --weights-dir DIR    Pretrained weights directory (default: <base>[/<app>]/weights/<device>/<pretrained>[-exclude-<pct>-<seed>])
  --gguf-path PATH     llama only: path to GGUF model (default: /scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf)
  --account NAME       Slurm account (default: $ACCOUNT or dphpc)
  --time HH:MM:SS      Slurm time limit (default: 06:00:00 for gb10 (milc, gromacs: 10:00:00), 24:00:00 otherwise)
  --output-dir DIR     Results folder (default: <base>[/<app>]/results/<device>/<pretrained>[-exclude-<pct>-<seed>]__<model>)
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
        --app)
            APP=${2:?--app requires llama, milc or gromacs}
            shift 2
            ;;
        --device)
            DEVICE=${2:?--device requires a value}
            shift 2
            ;;
        --pretrained)
            PRETRAINED=${2:?--pretrained requires a value}
            shift 2
            ;;
        --model)
            MODEL=${2:?--model requires a value}
            shift 2
            ;;
        --weights-dir)
            WEIGHTS_DIR=${2:?--weights-dir requires a path}
            shift 2
            ;;
        --gguf-path)
            GGUF_PATH=${2:?--gguf-path requires a path}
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
        --exclude-percent)
            EXCLUDE_PERCENT=${2:?--exclude-percent requires a number in [0, 100)}
            shift 2
            ;;
        --exclude-seed)
            EXCLUDE_SEED=${2:?--exclude-seed requires an integer}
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
if [[ ${#POSITIONAL[@]} -ge 2 && -z "$PRETRAINED" ]]; then
    PRETRAINED="${POSITIONAL[1]}"
fi
if [[ ${#POSITIONAL[@]} -ge 3 && -z "$MODEL" ]]; then
    MODEL="${POSITIONAL[2]}"
fi
if [[ ${#POSITIONAL[@]} -gt 3 ]]; then
    die "unexpected extra positional arguments: ${POSITIONAL[*]:3}"
fi

case "$APP" in
    llama) APP_DIR="$BASE_DIR"; JOB_PREFIX="active-sampling" ;;
    milc) APP_DIR="$BASE_DIR/milc"; JOB_PREFIX="active-sampling-milc" ;;
    gromacs) APP_DIR="$BASE_DIR/gromacs"; JOB_PREFIX="active-sampling-gromacs" ;;
    *)
        die "invalid --app '$APP' (expected llama, milc or gromacs)"
        ;;
esac

case "$DEVICE" in
    1080ti|2080ti|5060ti|gb10) ;;
    "")
        die "missing required --device (expected 1080ti, 2080ti, 5060ti, or gb10)"
        ;;
    *)
        die "invalid --device '$DEVICE' (expected 1080ti, 2080ti, 5060ti, or gb10)"
        ;;
esac

[[ -n "$PRETRAINED" ]] || die "missing required --pretrained (explicit pretrained architecture or 'none')"
case "$PRETRAINED" in
    none|hardware|hardware-interactions|no-hardware|no-hardware-interactions|hardware-three-way|random-forest|catboost|gaussian-process|kernel-ridge|support-vector|small-mlp|smac-forest|bayes-pairs|sparse-bayes|no-hardware-random-forest|no-hardware-catboost|no-hardware-gaussian-process|no-hardware-kernel-ridge|no-hardware-support-vector|no-hardware-small-mlp) ;;
    *)
        die "invalid --pretrained '$PRETRAINED' (must be 'none' or one of ml.models.MODEL_TYPES except 'random')"
        ;;
esac

[[ -n "$MODEL" ]] || die "missing required --model (explicit online model architecture)"
case "$MODEL" in
    hardware|hardware-interactions|no-hardware|no-hardware-interactions|hardware-three-way|random|random-forest|catboost|gaussian-process|kernel-ridge|support-vector|small-mlp|smac-forest|bayes-pairs|sparse-bayes|no-hardware-random-forest|no-hardware-catboost|no-hardware-gaussian-process|no-hardware-kernel-ridge|no-hardware-support-vector|no-hardware-small-mlp) ;;
    *)
        die "invalid --model '$MODEL' (must be one of ml.models.MODEL_TYPES)"
        ;;
esac

if [[ "$MODEL" == "random" && "$PRETRAINED" != "none" ]]; then
    die "random online model requires --pretrained none (random sampling cannot correct a historical model)"
fi

if [[ ! "$EXCLUDE_PERCENT" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    die "--exclude-percent must be a number in [0, 100): $EXCLUDE_PERCENT"
fi
PCT_TAG="$(awk -v p="$EXCLUDE_PERCENT" 'BEGIN {
    if (p < 0 || p >= 100) exit 1
    if (p == 0) exit 0
    s = sprintf("%.10f", p)
    sub(/\.?0+$/, "", s)
    print s
}')" || die "--exclude-percent must be in [0, 100): $EXCLUDE_PERCENT"
[[ "$EXCLUDE_SEED" =~ ^-?[0-9]+$ ]] || die "--exclude-seed must be an integer: $EXCLUDE_SEED"
if [[ -n "$PCT_TAG" && "$PRETRAINED" == "none" ]]; then
    die "--exclude-percent cannot be used with --pretrained none"
fi
EXCLUDE_SUFFIX=""
EXCLUDE_ARGS=""
if [[ -n "$PCT_TAG" ]]; then
    EXCLUDE_SUFFIX="-exclude-${PCT_TAG}-${EXCLUDE_SEED}"
    EXCLUDE_ARGS=" --exclude-percent $EXCLUDE_PERCENT --exclude-seed $EXCLUDE_SEED"
fi
WEIGHTS_NAME="${PRETRAINED}${EXCLUDE_SUFFIX}"

if [[ -z "$WEIGHTS_DIR" ]]; then
    WEIGHTS_DIR="$APP_DIR/weights/$DEVICE/$WEIGHTS_NAME"
fi

[[ "$STEPS" =~ ^[1-9][0-9]*$ ]] || die "--steps must be a positive integer: $STEPS"
[[ "$INITIAL" =~ ^[1-9][0-9]*$ ]] || die "--initial must be a positive integer: $INITIAL"
[[ "$SEED" =~ ^-?[0-9]+$ ]] || die "--seed must be an integer: $SEED"

if [[ -z "$TIME_LIMIT" ]]; then
    if [[ "$DEVICE" == "gb10" && ( "$APP" == "milc" || "$APP" == "gromacs" ) ]]; then
        # ~5 min per QUDA + MILC build on GB10, ~35-45 builds per 25-step session
        # (GROMACS: ~10 min per build + 4 mdruns on GB10)
        TIME_LIMIT="10:00:00"
    elif [[ "$DEVICE" == "gb10" ]]; then
        TIME_LIMIT="06:00:00"
    else
        TIME_LIMIT="24:00:00"
    fi
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$APP_DIR/results/$DEVICE/${WEIGHTS_NAME}__${MODEL}"
fi

LOG_DIR="$BASE_DIR/logs"

SBATCH_CMD=(
    sbatch
    --account="$ACCOUNT"
    --gpus="${DEVICE}:1"
    --time="$TIME_LIMIT"
    --job-name="${JOB_PREFIX}-${DEVICE}-${WEIGHTS_NAME}-${MODEL}"
    --output="$LOG_DIR/${JOB_PREFIX}-%j.out"
    --export="ALL,SAMPLING_APP=$APP,REPO_DIR=$REPO_DIR,STEPS=$STEPS,INITIAL=$INITIAL,SEED=$SEED,PRETRAINED=$PRETRAINED,MODEL=$MODEL,PRETRAIN_EXCLUDE_PERCENT=$EXCLUDE_PERCENT,PRETRAIN_EXCLUDE_SEED=$EXCLUDE_SEED,OUTPUT_DIR=$OUTPUT_DIR,WEIGHTS_DIR=$WEIGHTS_DIR,GGUF_PATH=$GGUF_PATH"
    "$REPO_DIR/active-sampling/student-cluster/active_sampling.sbatch"
    "$DEVICE"
    "$PRETRAINED"
    "$MODEL"
)

if "$DRY_RUN"; then
    printf '%q ' "${SBATCH_CMD[@]}"
    echo
    exit 0
fi

if [[ ! -f "$WEIGHTS_DIR/config.json" || ! -f "$WEIGHTS_DIR/space.json" ]]; then
    die "pretrained weights not found in $WEIGHTS_DIR; run ./active-sampling/student-cluster/setup_cluster.sh --app $APP --pretrained $PRETRAINED$EXCLUDE_ARGS on the headnode first"
fi
if [[ "$PRETRAINED" != "none" && ! -f "$WEIGHTS_DIR/pretrained-${PRETRAINED}.joblib" ]]; then
    die "missing $WEIGHTS_DIR/pretrained-${PRETRAINED}.joblib; run ./active-sampling/student-cluster/setup_cluster.sh --app $APP --pretrained $PRETRAINED$EXCLUDE_ARGS on the headnode first"
fi

mkdir -p "$LOG_DIR" "$OUTPUT_DIR"
exec "${SBATCH_CMD[@]}"
