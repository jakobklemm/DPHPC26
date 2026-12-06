#!/usr/bin/env bash
#SBATCH --job-name=active-sampling
#SBATCH --account=dphpc
#SBATCH --time=24:00:00
#SBATCH --output=active-sampling-%j.out
#
# Slurm job for llama.cpp CUDA active sampling (25 steps by default) on the ETH student cluster.
# Use submit.sh --device <dev> --pretrained <arch|none> --model <arch>
# (or sbatch --gpus=<device>:1 ... active_sampling.sbatch <device> <pretrained> <model>).
# Installs no external dependencies at runtime.
set -euo pipefail

die() {
    echo "active_sampling.sbatch: $*" >&2
    exit 1
}

DEVICE="${1:-${CUDA_DEVICE:-}}"
PRETRAINED="${2:-${PRETRAINED:-}}"
MODEL="${3:-${MODEL:-}}"

BASE_SCRATCH="${ACTIVE_SAMPLING_BASE:-/scratch/users/$USER/active-sampling}"
STEPS="${STEPS:-25}"
INITIAL="${INITIAL:-2}"
SEED="${SEED:-0}"
LLAMA_COMMIT="${LLAMA_COMMIT:-922f53ed33365630999867c218fefef9a3d9fd22}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
GGUF_NAME="${GGUF_NAME:-qwen2.5-3b-instruct-q4_k_m.gguf}"
GGUF_PATH="${GGUF_PATH:-/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf}"
GGUF_URL="${GGUF_URL:-https://dphpc.cdn.jeykey.net/qwen2.5-3b-instruct-q4_k_m.gguf}"

[[ -n "$DEVICE" ]] || die "missing CUDA device parameter (1080ti | 2080ti | 5060ti | gb10)"
[[ -n "$PRETRAINED" ]] || die "missing PRETRAINED parameter (explicit pretrained architecture or 'none')"
[[ -n "$MODEL" ]] || die "missing MODEL parameter (explicit online model architecture)"
WEIGHTS_DIR="${WEIGHTS_DIR:-$BASE_SCRATCH/weights/$DEVICE/$PRETRAINED}"

case "$DEVICE" in
    1080ti)
        EXPECTED_GPU="1080 Ti"
        EXPECTED_ARCH="x86_64"
        ;;
    2080ti)
        EXPECTED_GPU="2080 Ti"
        EXPECTED_ARCH="x86_64"
        ;;
    5060ti)
        EXPECTED_GPU="5060 Ti"
        EXPECTED_ARCH="x86_64"
        ;;
    gb10)
        EXPECTED_GPU="GB10"
        EXPECTED_ARCH="aarch64"
        ;;
    *)
        die "unsupported CUDA device '$DEVICE' (expected 1080ti, 2080ti, 5060ti, or gb10)"
        ;;
esac

OUTPUT_DIR="${OUTPUT_DIR:-$BASE_SCRATCH/results/$DEVICE/${PRETRAINED}__${MODEL}}"

REPO_DIR="${REPO_DIR:-}"
for candidate in \
    "$REPO_DIR" \
    "${SLURM_SUBMIT_DIR:-}" \
    "${SLURM_SUBMIT_DIR:-}/../.." \
    "/scratch/users/$USER/dphpc26"
do
    if [[ -n "$candidate" && -f "$candidate/docker/sample.py" && -f "$candidate/llama/clang-cuda.patch" ]]; then
        REPO_DIR="$(cd "$candidate" && pwd)"
        break
    fi
done
[[ -n "$REPO_DIR" && -f "$REPO_DIR/docker/sample.py" ]] || die "could not locate dphpc26 repository; set REPO_DIR"

source "$REPO_DIR/active-sampling/student-cluster/env-active-sampling.sh"

ACTUAL_ARCH="$(uname -m)"
[[ "$ACTUAL_ARCH" == "$EXPECTED_ARCH" ]] || die "device '$DEVICE' expects arch '$EXPECTED_ARCH', got '$ACTUAL_ARCH'"

echo "=== Job Info ==="
echo "job_id=${SLURM_JOB_ID:-local} node=$(hostname) arch=$ACTUAL_ARCH cpus=$(nproc) device=$DEVICE start=$(date -Is)"
echo "repo=$REPO_DIR weights=$WEIGHTS_DIR output=$OUTPUT_DIR steps=$STEPS initial=$INITIAL seed=$SEED pretrained=$PRETRAINED model=$MODEL"
lscpu | grep -E "Model name|Architecture" || true
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader
clang++ --version | head -1
cmake --version | head -1
nvcc --version | tail -1
python3 --version

nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$EXPECTED_GPU" \
    || die "allocated GPU does not match expected '$EXPECTED_GPU'"

python3 -c "import joblib, numpy, pandas, sklearn" \
    || die "missing Python ML dependencies in $VIRTUAL_ENV"

python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from ml.models import MODEL_TYPES; sys.exit(0 if sys.argv[2] in MODEL_TYPES else 1)' "$REPO_DIR" "$MODEL" \
    || die "invalid MODEL '$MODEL' (must be one of ml.models.MODEL_TYPES)"
if [[ "$PRETRAINED" == *catboost* || "$MODEL" == *catboost* ]]; then
    python3 -c "import catboost" \
        || die "pretrained='$PRETRAINED' or model='$MODEL' requires catboost; re-run setup_cluster.sh with --with-catboost"
fi

if [[ "$DEVICE" == "gb10" ]]; then
    /usr/bin/drop-caches 2>/dev/null || true
fi

JOB_TMP="/tmp/${USER}-active-sampling-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP/sampler" "$JOB_TMP/gguf" "$JOB_TMP/work" "$OUTPUT_DIR"
trap 'rm -rf -- "$JOB_TMP"' EXIT

echo "=== Loading pretrained weights from $WEIGHTS_DIR ==="
test -f "$WEIGHTS_DIR/config.json" || die "weights directory missing config.json: $WEIGHTS_DIR (run setup_cluster.sh first)"
test -f "$WEIGHTS_DIR/space.json" || die "weights directory missing space.json: $WEIGHTS_DIR (run setup_cluster.sh first)"
if [[ "$PRETRAINED" != "none" ]]; then
    test -f "$WEIGHTS_DIR/pretrained-${PRETRAINED}.joblib" \
        || die "weights directory missing pretrained-${PRETRAINED}.joblib: $WEIGHTS_DIR (run setup_cluster.sh first)"
fi
cp -r "$WEIGHTS_DIR/." "$JOB_TMP/sampler/"

if [[ -s "$GGUF_PATH" && -r "$GGUF_PATH" ]]; then
    echo "=== Using shared GGUF model at $GGUF_PATH ==="
    ln -s "$GGUF_PATH" "$JOB_TMP/gguf/$GGUF_NAME"
else
    echo "=== Shared GGUF not found at $GGUF_PATH; downloading from $GGUF_URL ==="
    curl --fail --silent --show-error --location --retry 5 --retry-delay 5 \
        --output "$JOB_TMP/gguf/$GGUF_NAME" "$GGUF_URL"
fi
test -s "$JOB_TMP/gguf/$GGUF_NAME" || die "GGUF file is empty: $JOB_TMP/gguf/$GGUF_NAME"

echo "=== Cloning llama.cpp ($LLAMA_COMMIT) and applying clang-cuda.patch ==="
LLAMA_SOURCE="$JOB_TMP/llama.cpp"
git init -q "$LLAMA_SOURCE"
git -C "$LLAMA_SOURCE" remote add origin "$LLAMA_REPO"
git -C "$LLAMA_SOURCE" fetch --depth 1 origin "$LLAMA_COMMIT"
git -C "$LLAMA_SOURCE" checkout --detach "$LLAMA_COMMIT"
git -C "$LLAMA_SOURCE" apply "$REPO_DIR/llama/clang-cuda.patch"
grep -q 'CMAKE_CUDA_COMPILER_ID STREQUAL "Clang"' "$LLAMA_SOURCE/ggml/src/ggml-cuda/CMakeLists.txt" \
    || die "clang-cuda.patch verification failed"

export ACTIVE_SAMPLING_DEVICE=cuda
export ACTIVE_SAMPLING_STEPS="$STEPS"
export SAMPLER_DIR="$JOB_TMP/sampler"
export LLAMA_SOURCE="$LLAMA_SOURCE"
export LLAMA_CLANG_SRC="$LLAMA_SOURCE"
export LLAMA_GGUF_DIR="$JOB_TMP/gguf"
export WORKDIR="$JOB_TMP/work"
export OUTPUT_DIR="$OUTPUT_DIR"
export LLAMA_THREADS="$(nproc)"
export GP_WARNINGS_LOG="$OUTPUT_DIR/gp-warnings-${SLURM_JOB_ID:-local}.log"

echo "=== Running active sampling ($STEPS steps) ==="
SAMPLE_ARGS=(
    --steps "$STEPS"
    --initial "$INITIAL"
    --seed "$SEED"
    --output "$OUTPUT_DIR"
)
if [[ -n "$MODEL" ]]; then
    SAMPLE_ARGS+=(--model "$MODEL")
fi
python3 "$REPO_DIR/docker/sample.py" "${SAMPLE_ARGS[@]}"

echo "=== Active sampling finished ($(date -Is)) ==="
