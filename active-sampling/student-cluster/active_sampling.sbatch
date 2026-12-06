#!/usr/bin/env bash
#SBATCH --job-name=active-sampling
#SBATCH --account=dphpc
#SBATCH --time=24:00:00
#SBATCH --output=active-sampling-%j.out
#
# Slurm job for llama.cpp CUDA active sampling (25 steps by default) on the ETH student cluster.
# Pass the target CUDA device via `sbatch --gpus=<device>:1 ... active_sampling.sbatch <device> <weights_url> <gguf_url> [model]`
# or use submit.sh (MODEL can also be passed via env). Installs no external dependencies at runtime.
set -euo pipefail

die() {
    echo "active_sampling.sbatch: $*" >&2
    exit 1
}

DEVICE="${1:-${CUDA_DEVICE:-}}"
WEIGHTS_URL="${2:-${WEIGHTS_URL:-}}"
GGUF_URL="${3:-${GGUF_URL:-}}"
MODEL="${4:-${MODEL:-}}"

STEPS="${STEPS:-25}"
INITIAL="${INITIAL:-2}"
SEED="${SEED:-0}"
LLAMA_COMMIT="${LLAMA_COMMIT:-922f53ed33365630999867c218fefef9a3d9fd22}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
GGUF_NAME="${GGUF_NAME:-qwen2.5-3b-instruct-q4_k_m.gguf}"

if [[ -z "$GGUF_URL" && -n "${S3_BASE_URL:-}" ]]; then
    GGUF_URL="${S3_BASE_URL%/}/${GGUF_NAME}"
fi

[[ -n "$DEVICE" ]] || die "missing CUDA device parameter (1080ti | 2080ti | 5060ti | gb10)"
[[ -n "$WEIGHTS_URL" ]] || die "missing WEIGHTS_URL (public S3 URL to weights .tar.gz)"
[[ -n "$GGUF_URL" ]] || die "missing GGUF_URL (public S3 URL to $GGUF_NAME)"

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

OUTPUT_DIR="${OUTPUT_DIR:-/scratch/users/$USER/active-sampling/results/$DEVICE}"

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
echo "repo=$REPO_DIR output=$OUTPUT_DIR steps=$STEPS initial=$INITIAL seed=$SEED model=${MODEL:-from-weights}"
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

if [[ -n "$MODEL" ]]; then
    python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from ml.models import MODEL_TYPES; sys.exit(0 if sys.argv[2] in MODEL_TYPES else 1)' "$REPO_DIR" "$MODEL" \
        || die "invalid MODEL '$MODEL' (must be one of ml.models.MODEL_TYPES)"
    if [[ "$MODEL" == *catboost* ]]; then
        python3 -c "import catboost" \
            || die "model '$MODEL' requires catboost; re-run setup_cluster.sh with --with-catboost"
    fi
fi

if [[ "$DEVICE" == "gb10" ]]; then
    /usr/bin/drop-caches 2>/dev/null || true
fi

JOB_TMP="/tmp/${USER}-active-sampling-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP/sampler" "$JOB_TMP/gguf" "$JOB_TMP/work" "$OUTPUT_DIR"
trap 'rm -rf -- "$JOB_TMP"' EXIT

echo "=== Downloading pretrained weights bundle ==="
curl --fail --silent --show-error --location --retry 5 --retry-delay 5 \
    --output "$JOB_TMP/weights.tar.gz" "$WEIGHTS_URL"
test -s "$JOB_TMP/weights.tar.gz" || die "downloaded weights archive is empty"
tar -xzf "$JOB_TMP/weights.tar.gz" -C "$JOB_TMP/sampler"
test -f "$JOB_TMP/sampler/config.json" || die "weights archive missing config.json"
test -f "$JOB_TMP/sampler/space.json" || die "weights archive missing space.json"

echo "=== Downloading GGUF model ($GGUF_NAME) ==="
curl --fail --silent --show-error --location --retry 5 --retry-delay 5 \
    --output "$JOB_TMP/gguf/$GGUF_NAME" "$GGUF_URL"
test -s "$JOB_TMP/gguf/$GGUF_NAME" || die "downloaded GGUF file is empty"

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
