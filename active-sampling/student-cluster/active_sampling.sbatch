#!/usr/bin/env bash
#SBATCH --job-name=active-sampling
#SBATCH --account=dphpc
#SBATCH --time=24:00:00
#SBATCH --output=active-sampling-%j.out
#
# Slurm job for CUDA active sampling (25 steps by default) on the ETH student cluster:
# llama.cpp (default), MILC + QUDA (SAMPLING_APP=milc) or GROMACS (SAMPLING_APP=gromacs).
# Use submit.sh [--app milc|gromacs] --device <dev> --pretrained <arch|none> --model <arch>
# (or sbatch --gpus=<device>:1 --export=ALL,SAMPLING_APP=milc ... active_sampling.sbatch <device> <pretrained> <model>).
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
SAMPLING_APP="${SAMPLING_APP:-llama}"
case "$SAMPLING_APP" in
    llama) APP_NAME="llama.cpp"; APP_SCRATCH="$BASE_SCRATCH" ;;
    milc) APP_NAME="milc"; APP_SCRATCH="$BASE_SCRATCH/milc" ;;
    gromacs) APP_NAME="gromacs"; APP_SCRATCH="$BASE_SCRATCH/gromacs" ;;
    *) die "unsupported SAMPLING_APP '$SAMPLING_APP' (expected llama, milc or gromacs)" ;;
esac
# MILC: sources (git checkouts), thermalized lattices and QUDA's CPM downloads, read-only from the campaign folder
MILC_SHARED="${MILC_SHARED:-/scratch/users/tlemagnan/milc-campaign}"
# GROMACS: release source tree (2026.4), FFTW tarball and benchmark inputs of the GPU campaigns, read-only
GROMACS_SHARED="${GROMACS_SHARED:-/scratch/users/tlemagnan/gromacs-campaign/gromacs}"
GROMACS_CCCL="${GROMACS_CCCL:-/scratch/users/tlemagnan/clang-cuda-test/cccl-3.4.3}"
STEPS="${STEPS:-25}"
INITIAL="${INITIAL:-2}"
SEED="${SEED:-0}"
PRETRAIN_EXCLUDE_PERCENT="${PRETRAIN_EXCLUDE_PERCENT:-0}"
PRETRAIN_EXCLUDE_SEED="${PRETRAIN_EXCLUDE_SEED:-0}"
LLAMA_COMMIT="${LLAMA_COMMIT:-922f53ed33365630999867c218fefef9a3d9fd22}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
GGUF_NAME="${GGUF_NAME:-qwen2.5-3b-instruct-q4_k_m.gguf}"
GGUF_PATH="${GGUF_PATH:-/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf}"
GGUF_URL="${GGUF_URL:-https://dphpc.cdn.jeykey.net/qwen2.5-3b-instruct-q4_k_m.gguf}"

[[ -n "$DEVICE" ]] || die "missing CUDA device parameter (1080ti | 2080ti | 5060ti | gb10)"
[[ -n "$PRETRAINED" ]] || die "missing PRETRAINED parameter (explicit pretrained architecture or 'none')"
[[ -n "$MODEL" ]] || die "missing MODEL parameter (explicit online model architecture)"
if [[ ! "$PRETRAIN_EXCLUDE_PERCENT" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    die "PRETRAIN_EXCLUDE_PERCENT must be a number in [0, 100): $PRETRAIN_EXCLUDE_PERCENT"
fi
PCT_TAG="$(awk -v p="$PRETRAIN_EXCLUDE_PERCENT" 'BEGIN {
    if (p < 0 || p >= 100) exit 1
    if (p == 0) exit 0
    s = sprintf("%.10f", p)
    sub(/\.?0+$/, "", s)
    print s
}')" || die "PRETRAIN_EXCLUDE_PERCENT must be in [0, 100): $PRETRAIN_EXCLUDE_PERCENT"
[[ "$PRETRAIN_EXCLUDE_SEED" =~ ^-?[0-9]+$ ]] || die "PRETRAIN_EXCLUDE_SEED must be an integer: $PRETRAIN_EXCLUDE_SEED"
if [[ -n "$PCT_TAG" && "$PRETRAINED" == "none" ]]; then
    die "PRETRAIN_EXCLUDE_PERCENT cannot be used with PRETRAINED=none"
fi
EXCLUDE_SUFFIX=""
if [[ -n "$PCT_TAG" ]]; then
    EXCLUDE_SUFFIX="-exclude-${PCT_TAG}-${PRETRAIN_EXCLUDE_SEED}"
fi
WEIGHTS_NAME="${PRETRAINED}${EXCLUDE_SUFFIX}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$APP_SCRATCH/weights/$DEVICE/$WEIGHTS_NAME}"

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

OUTPUT_DIR="${OUTPUT_DIR:-$APP_SCRATCH/results/$DEVICE/${WEIGHTS_NAME}__${MODEL}}"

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
echo "app=$APP_NAME repo=$REPO_DIR weights=$WEIGHTS_DIR output=$OUTPUT_DIR steps=$STEPS initial=$INITIAL seed=$SEED pretrained=$PRETRAINED model=$MODEL exclude_percent=$PRETRAIN_EXCLUDE_PERCENT exclude_seed=$PRETRAIN_EXCLUDE_SEED"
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
    python3 - "$WEIGHTS_DIR/config.json" "$PRETRAIN_EXCLUDE_PERCENT" "$PRETRAIN_EXCLUDE_SEED" <<'PY' \
        || die "weights directory exclusion settings do not match requested PRETRAIN_EXCLUDE_PERCENT/PRETRAIN_EXCLUDE_SEED"
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text())
exp_pct = float(sys.argv[2])
exp_seed = int(sys.argv[3])
act_pct = float(cfg.get("exclude_percent") or 0.0)
act_seed = int(cfg.get("exclude_seed") or 0) if act_pct else 0
if act_pct != exp_pct or (exp_pct and act_seed != exp_seed):
    print(
        f"config.json mismatch: expected exclude_percent={exp_pct}, exclude_seed={exp_seed}; "
        f"got exclude_percent={act_pct}, exclude_seed={act_seed}",
        file=sys.stderr,
    )
    sys.exit(1)
PY
fi
cp -r "$WEIGHTS_DIR/." "$JOB_TMP/sampler/"

export ACTIVE_SAMPLING_APP="$APP_NAME"
export ACTIVE_SAMPLING_DEVICE=cuda
export ACTIVE_SAMPLING_STEPS="$STEPS"
export SAMPLER_DIR="$JOB_TMP/sampler"
export WORKDIR="$JOB_TMP/work"
export OUTPUT_DIR="$OUTPUT_DIR"
export GP_WARNINGS_LOG="$OUTPUT_DIR/gp-warnings-${SLURM_JOB_ID:-local}.log"

if [[ "$SAMPLING_APP" == "milc" ]]; then
    echo "=== Using shared MILC + QUDA sources and lattices from $MILC_SHARED ==="
    export MILC_SRC="$MILC_SHARED/src/milc_qcd"
    export QUDA_SRC="$MILC_SHARED/src/quda"
    export MILC_DATA="$MILC_SHARED/data"
    export LLVM_BIN="$LLVM_DIR/bin"
    for required in "$MILC_SRC/CMakeLists.txt" "$QUDA_SRC/CMakeLists.txt" \
        "$MILC_DATA/lattice.l16161616" "$MILC_SHARED/cpm-cache"; do
        [[ -r "$required" ]] || die "missing shared MILC input: $required"
    done
    echo "milc=$(git -C "$MILC_SRC" rev-parse --short HEAD) quda=$(git -C "$QUDA_SRC" rev-parse --short HEAD)"
    # CPM wants a writable cache: copy the downloads (Eigen, CCCL) into the job, no network needed.
    cp -r "$MILC_SHARED/cpm-cache" "$JOB_TMP/cpm-cache"
    export CPM_SOURCE_CACHE="$JOB_TMP/cpm-cache"
    # Every configuration builds QUDA fresh; the install is deleted after each run (scratch file quota).
    export QUDA_CACHE="$JOB_TMP/quda"
    # Parallel compile jobs = all CPUs of the job; OpenMP threads = its physical cores (docker/sample.py),
    # as in the measurement campaigns (4 on a 2080 Ti job, 10 on GB10).
    export MILC_WORKERS="$(nproc)"

    echo "=== Running MILC active sampling ($STEPS steps) ==="
    python3 "$REPO_DIR/docker/sample.py" --steps "$STEPS" --initial "$INITIAL" --seed "$SEED" \
        --output "$OUTPUT_DIR" --model "$MODEL"
    echo "=== Active sampling finished ($(date -Is)) ==="
    exit 0
fi

if [[ "$SAMPLING_APP" == "gromacs" ]]; then
    echo "=== Using shared GROMACS source, FFTW and inputs from $GROMACS_SHARED ==="
    export GROMACS_SRC="$GROMACS_SHARED/gromacs-src"
    export GROMACS_FFTW="$GROMACS_SHARED/fftw-3.3.10.tar.gz"
    export GROMACS_INPUTS="$GROMACS_SHARED/inputs"
    # CUDA's own cub does not compile with clang 22: the GPU campaigns used CCCL 3.4.3
    export CCCL_DIR="$GROMACS_CCCL"
    for required in "$GROMACS_SRC/CMakeLists.txt" "$GROMACS_FFTW" "$GROMACS_INPUTS/water_0096.tpr" \
        "$CCCL_DIR/cub/cub"; do
        [[ -r "$required" ]] || die "missing shared GROMACS input: $required"
    done
    # Same input as every GPU campaign run in gromacs/results (water_0096, 96k atoms)
    echo "ffaeb36ad0f1772b5a3ec3610639705724e3f4dbd5d05fbd22dd3f05bbda2203  $GROMACS_INPUTS/water_0096.tpr" \
        | sha256sum -c - || die "water_0096.tpr differs from the campaign input"
    # Parallel compile jobs = all CPUs of the job; OpenMP threads = its physical cores (docker/sample.py),
    # as in the GPU campaigns (4 on a 2080 Ti job, 3 on a 5060 Ti job). The GB10 campaign ran mdrun on all
    # 20 CPUs (gromacs/jobs/campaign_gb10.sbatch: --threads $(nproc)), but lscpu numbers its cores so that the
    # physical-core count would be 10: use every CPU there.
    export GROMACS_WORKERS="$(nproc)"
    if [[ "$DEVICE" == "gb10" ]]; then
        export GROMACS_THREADS="$(nproc)"
    fi

    echo "=== Running GROMACS active sampling ($STEPS steps) ==="
    python3 "$REPO_DIR/docker/sample.py" --steps "$STEPS" --initial "$INITIAL" --seed "$SEED" \
        --output "$OUTPUT_DIR" --model "$MODEL"
    echo "=== Active sampling finished ($(date -Is)) ==="
    exit 0
fi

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

export LLAMA_SOURCE="$LLAMA_SOURCE"
export LLAMA_CLANG_SRC="$LLAMA_SOURCE"
export LLAMA_GGUF_DIR="$JOB_TMP/gguf"
export LLAMA_THREADS="$(nproc)"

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
