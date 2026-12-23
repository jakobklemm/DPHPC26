#!/usr/bin/env bash
# One-time setup on the ETH student cluster headnode (uses 0 GPU hours):
# 1. Creates prebuilt Python virtual environments under /scratch/users/$USER/active-sampling/
# 2. Trains the pretrained active-sampling weights on the headnode for each target GPU
#    and writes them to /scratch/users/$USER/active-sampling/weights/<device>/ (llama.cpp)
#    or /scratch/users/$USER/active-sampling/<app>/weights/<device>/ (--app milc, --app gromacs)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BASE_DIR="/scratch/users/$USER/active-sampling"
APP="llama"
TARGET_ARCH="all"
WITH_CATBOOST=false
FORCE_VENV=false
PRETRAINED=""
SEED=0
EXCLUDE_PERCENT="${PRETRAIN_EXCLUDE_PERCENT:-0}"
EXCLUDE_SEED="${PRETRAIN_EXCLUDE_SEED:-0}"
GGUF_PATH="${GGUF_PATH:-/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.12}"

usage() {
    cat <<'EOF'
Usage: setup_cluster.sh --pretrained <arch|none> [options]

Required:
  --pretrained ARCH        Pretrained model architecture to train (none, or any ml.models.MODEL_TYPES except random)

Options:
  --app llama|milc|gromacs Application (default: llama); milc/gromacs weights go to <base-dir>/<app>/weights
  --base-dir DIR           Base directory on scratch (default: /scratch/users/$USER/active-sampling)
  --arch x86_64|aarch64|all
                           Target architectures to prepare & train (default: all)
  --with-catboost          Also install catboost (required when --pretrained is catboost/no-hardware-catboost)
  --force-venv             Recreate Python venvs even if they already exist
  --seed N                 Training seed (default: 0)
  --exclude-percent PCT    Randomly exclude PCT% of raw pretraining runs (0-100, default: 0)
  --exclude-seed N         Random seed for --exclude-percent (default: 0)
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --app)
            APP=${2:?--app requires llama, milc or gromacs}
            shift 2
            ;;
        --base-dir)
            BASE_DIR=${2:?--base-dir requires a path}
            shift 2
            ;;
        --arch)
            TARGET_ARCH=${2:?--arch requires x86_64|aarch64|all}
            shift 2
            ;;
        --with-catboost)
            WITH_CATBOOST=true
            shift
            ;;
        --force-venv)
            FORCE_VENV=true
            shift
            ;;
        --pretrained)
            PRETRAINED=${2:?--pretrained requires an architecture}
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
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "setup_cluster.sh: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$PRETRAINED" ]]; then
    echo "setup_cluster.sh: missing required --pretrained <arch|none>" >&2
    usage >&2
    exit 2
fi

case "$PRETRAINED" in
    none|hardware|hardware-interactions|no-hardware|no-hardware-interactions|hardware-three-way|random-forest|catboost|gaussian-process|kernel-ridge|support-vector|small-mlp|smac-forest|bayes-pairs|sparse-bayes|no-hardware-random-forest|no-hardware-catboost|no-hardware-gaussian-process|no-hardware-kernel-ridge|no-hardware-support-vector|no-hardware-small-mlp) ;;
    *)
        echo "setup_cluster.sh: invalid --pretrained '$PRETRAINED' (must be 'none' or one of ml.models.MODEL_TYPES except 'random')" >&2
        exit 2
        ;;
esac

if [[ ! "$EXCLUDE_PERCENT" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "setup_cluster.sh: --exclude-percent must be a number in [0, 100): $EXCLUDE_PERCENT" >&2
    exit 2
fi
PCT_TAG="$(awk -v p="$EXCLUDE_PERCENT" 'BEGIN {
    if (p < 0 || p >= 100) exit 1
    if (p == 0) exit 0
    s = sprintf("%.10f", p)
    sub(/\.?0+$/, "", s)
    print s
}')" || {
    echo "setup_cluster.sh: --exclude-percent must be in [0, 100): $EXCLUDE_PERCENT" >&2
    exit 2
}
if [[ ! "$EXCLUDE_SEED" =~ ^-?[0-9]+$ ]]; then
    echo "setup_cluster.sh: --exclude-seed must be an integer: $EXCLUDE_SEED" >&2
    exit 2
fi
if [[ -n "$PCT_TAG" && "$PRETRAINED" == "none" ]]; then
    echo "setup_cluster.sh: --exclude-percent cannot be used with --pretrained none" >&2
    exit 2
fi
EXCLUDE_SUFFIX=""
EXCLUDE_ARGS=""
if [[ -n "$PCT_TAG" ]]; then
    EXCLUDE_SUFFIX="-exclude-${PCT_TAG}-${EXCLUDE_SEED}"
    EXCLUDE_ARGS=" --exclude-percent $EXCLUDE_PERCENT --exclude-seed $EXCLUDE_SEED"
fi
WEIGHTS_NAME="${PRETRAINED}${EXCLUDE_SUFFIX}"

if [[ "$PRETRAINED" == *catboost* ]]; then
    WITH_CATBOOST=true
fi

case "$APP" in
    llama) APP_NAME="llama.cpp"; APP_DIR="$BASE_DIR" ;;
    milc) APP_NAME="milc"; APP_DIR="$BASE_DIR/milc" ;;
    gromacs) APP_NAME="gromacs"; APP_DIR="$BASE_DIR/gromacs" ;;
    *)
        echo "setup_cluster.sh: invalid --app '$APP' (expected llama, milc or gromacs)" >&2
        exit 2
        ;;
esac

case "$TARGET_ARCH" in
    x86_64|aarch64|all) ;;
    *)
        echo "setup_cluster.sh: invalid --arch '$TARGET_ARCH' (expected x86_64, aarch64, or all)" >&2
        exit 2
        ;;
esac

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "setup_cluster.sh: Python interpreter not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_NODOT="${PY_VER//./}"

mkdir -p "$BASE_DIR/logs" "$APP_DIR/results" "$APP_DIR/weights"

echo "=== Checking shared Clang/CMake/Ninja toolchains ==="
for path in \
    /scratch/users/tlemagnan/clang-cuda-test/LLVM-22.1.8-Linux-X64/bin/clang++ \
    /scratch/users/tlemagnan/clang-cuda-test/LLVM-22.1.8-Linux-ARM64/bin/clang++ \
    /scratch/users/tlemagnan/milc-campaign/bin/cmake \
    /scratch/users/tlemagnan/milc-campaign/bin/ninja \
    /scratch/users/tlemagnan/milc-campaign/arm-bin/cmake \
    /scratch/users/tlemagnan/milc-campaign/arm-bin/ninja
do
    if [[ ! -r "$path" || ! -x "$path" ]]; then
        echo "setup_cluster.sh: required shared toolchain binary missing or unreadable: $path" >&2
        exit 1
    fi
done
/scratch/users/tlemagnan/clang-cuda-test/LLVM-22.1.8-Linux-X64/bin/clang++ --version | head -1
/scratch/users/tlemagnan/milc-campaign/bin/cmake --version | head -1
/scratch/users/tlemagnan/milc-campaign/bin/ninja --version | head -1

if [[ "$APP" == "milc" ]]; then
    # MILC + QUDA sources (git checkouts), thermalized lattices and QUDA's CPM downloads (Eigen, CCCL),
    # shared read-only from tlemagnan's campaign folder: jobs build from them without network access.
    echo "=== Checking shared MILC sources, lattices and QUDA dependencies ==="
    MILC_SHARED=/scratch/users/tlemagnan/milc-campaign
    for path in \
        "$MILC_SHARED/src/milc_qcd/CMakeLists.txt" \
        "$MILC_SHARED/src/quda/CMakeLists.txt" \
        "$MILC_SHARED/data/lattice.l8888" \
        "$MILC_SHARED/data/lattice.l16161616" \
        "$MILC_SHARED/cpm-cache"
    do
        if [[ ! -r "$path" ]]; then
            echo "setup_cluster.sh: shared MILC input missing or unreadable: $path" >&2
            exit 1
        fi
    done
    git -c safe.directory='*' -C "$MILC_SHARED/src/milc_qcd" rev-parse --short HEAD
    git -c safe.directory='*' -C "$MILC_SHARED/src/quda" rev-parse --short HEAD
fi

if [[ "$APP" == "gromacs" ]]; then
    # GROMACS 2026.4 release source, FFTW tarball and benchmark input of the GPU campaigns, and CCCL 3.4.3
    # (CUDA's own cub does not compile with clang 22), shared read-only: jobs build from them without network.
    echo "=== Checking shared GROMACS source, FFTW, inputs and CCCL ==="
    GROMACS_SHARED=/scratch/users/tlemagnan/gromacs-campaign/gromacs
    for path in \
        "$GROMACS_SHARED/gromacs-src/CMakeLists.txt" \
        "$GROMACS_SHARED/fftw-3.3.10.tar.gz" \
        "$GROMACS_SHARED/inputs/water_0096.tpr" \
        /scratch/users/tlemagnan/clang-cuda-test/cccl-3.4.3/cub/cub
    do
        if [[ ! -r "$path" ]]; then
            echo "setup_cluster.sh: shared GROMACS input missing or unreadable: $path" >&2
            exit 1
        fi
    done
    echo "ffaeb36ad0f1772b5a3ec3610639705724e3f4dbd5d05fbd22dd3f05bbda2203  $GROMACS_SHARED/inputs/water_0096.tpr" \
        | sha256sum -c -
fi

PKGS=("numpy" "pandas>=2.1" "scikit-learn>=1.7" "joblib")
if "$WITH_CATBOOST"; then
    PKGS+=("catboost")
fi

echo "Python interpreter: $PYTHON_BIN (Python $PY_VER)"
echo "ML packages:        ${PKGS[*]}"

TMP_SETUP="$(mktemp -d "/tmp/${USER}-active-sampling-setup-XXXXXX")"
trap 'rm -rf -- "$TMP_SETUP"' EXIT

PIP_BIN=""
TRAIN_PYTHON=""

if [[ "$TARGET_ARCH" == "x86_64" || "$TARGET_ARCH" == "all" ]]; then
    VENV_X86="$BASE_DIR/venv-x86_64"
    if "$FORCE_VENV" || [[ ! -x "$VENV_X86/bin/python" ]]; then
        echo "=== Creating x86_64 venv at $VENV_X86 ==="
        rm -rf "$VENV_X86"
        "$PYTHON_BIN" -m venv "$VENV_X86"
        "$VENV_X86/bin/python" -m pip install --upgrade pip
        "$VENV_X86/bin/python" -m pip install --no-cache-dir "${PKGS[@]}"
        "$VENV_X86/bin/python" -m pip check
    else
        echo "=== Reusing existing x86_64 venv at $VENV_X86 ==="
        if "$WITH_CATBOOST" && ! "$VENV_X86/bin/python" -c "import catboost" 2>/dev/null; then
            "$VENV_X86/bin/python" -m pip install --no-cache-dir catboost
        fi
    fi
    "$VENV_X86/bin/python" -c "
import importlib.metadata as m
import joblib, numpy, pandas, sklearn
print('x86_64 ok:', {p: m.version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'joblib')})
"
    PIP_BIN="$VENV_X86/bin/pip"
    TRAIN_PYTHON="$VENV_X86/bin/python"
fi

if [[ "$TARGET_ARCH" == "aarch64" || "$TARGET_ARCH" == "all" ]]; then
    VENV_ARM="$BASE_DIR/venv-aarch64"
    if ! "$FORCE_VENV" && [[ -d "$VENV_ARM/lib/python${PY_VER}/site-packages/numpy" ]] && { ! "$WITH_CATBOOST" || [[ -d "$VENV_ARM/lib/python${PY_VER}/site-packages/catboost" ]]; }; then
        echo "=== Reusing existing aarch64 venv at $VENV_ARM ==="
        if [[ -z "$TRAIN_PYTHON" ]]; then
            PIP_VENV="$TMP_SETUP/pip-venv"
            "$PYTHON_BIN" -m venv "$PIP_VENV"
            "$PIP_VENV/bin/python" -m pip install --upgrade pip
            "$PIP_VENV/bin/python" -m pip install --no-cache-dir "${PKGS[@]}"
            TRAIN_PYTHON="$PIP_VENV/bin/python"
        fi
    else
    echo "=== Creating aarch64 (GB10) venv at $VENV_ARM ==="
    if [[ -z "$PIP_BIN" ]]; then
        PIP_VENV="$TMP_SETUP/pip-venv"
        "$PYTHON_BIN" -m venv "$PIP_VENV"
        "$PIP_VENV/bin/python" -m pip install --upgrade pip
        "$PIP_VENV/bin/python" -m pip install --no-cache-dir "${PKGS[@]}"
        PIP_BIN="$PIP_VENV/bin/pip"
        TRAIN_PYTHON="$PIP_VENV/bin/python"
    fi

    # Pin exact versions from the headnode training Python so joblib.load matches on GB10
    mapfile -t PINNED_PKGS < <("$TRAIN_PYTHON" - "$WITH_CATBOOST" <<'PY'
import importlib.metadata as m
import sys

pkgs = ["numpy", "pandas", "scikit-learn", "joblib"]
if sys.argv[1].lower() == "true":
    pkgs.append("catboost")
for pkg in pkgs:
    print(f"{pkg}=={m.version(pkg)}")
PY
)

    WHEEL_DIR="$TMP_SETUP/wheels-aarch64"
    mkdir -p "$WHEEL_DIR"
    "$PIP_BIN" download \
        --dest "$WHEEL_DIR" \
        --only-binary=:all: \
        --python-version "$PY_NODOT" \
        --implementation cp \
        --abi "cp${PY_NODOT}" \
        --platform manylinux_2_28_aarch64 \
        --platform manylinux_2_17_aarch64 \
        --platform manylinux2014_aarch64 \
        "${PINNED_PKGS[@]}"

    rm -rf "$VENV_ARM"
    "$PYTHON_BIN" -m venv --without-pip "$VENV_ARM"
    SITE_DIR="$VENV_ARM/lib/python${PY_VER}/site-packages"
    mkdir -p "$SITE_DIR"

    "$PYTHON_BIN" - "$WHEEL_DIR" "$SITE_DIR" "$VENV_ARM" <<'PY'
import os
import shutil
import sys
import zipfile
from pathlib import Path

wheel_dir = Path(sys.argv[1])
site_dir = Path(sys.argv[2])
venv_dir = Path(sys.argv[3])
bin_dir = venv_dir / "bin"
include_dir = venv_dir / "include"

wheels = sorted(wheel_dir.glob("*.whl"))
if not wheels:
    raise SystemExit("No aarch64 wheels downloaded")

for wheel in wheels:
    print(f"  unpacking {wheel.name}")
    with zipfile.ZipFile(wheel) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if len(parts) >= 3 and parts[0].endswith(".data"):
                section = parts[1]
                rel = Path(*parts[2:])
                if section in ("purelib", "platlib"):
                    dest = site_dir / rel
                elif section == "scripts":
                    dest = bin_dir / rel
                elif section == "headers":
                    dest = include_dir / rel
                elif section == "data":
                    dest = venv_dir / rel
                else:
                    dest = site_dir / info.filename
            else:
                dest = site_dir / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            mode = (info.external_attr >> 16) & 0o777
            if mode:
                os.chmod(dest, mode)
PY

    for pkg in numpy pandas sklearn joblib; do
        if [[ ! -d "$SITE_DIR/$pkg" ]]; then
            echo "setup_cluster.sh: missing $pkg in $SITE_DIR" >&2
            exit 1
        fi
    done

    SAMPLE_SO="$(find "$SITE_DIR/numpy" -name '*.so' | head -1)"
    if [[ -n "$SAMPLE_SO" ]] && command -v file >/dev/null 2>&1; then
        echo "Sample aarch64 binary: $(file "$SAMPLE_SO")"
        if ! file "$SAMPLE_SO" | grep -qi "aarch64"; then
            echo "setup_cluster.sh: expected ARM aarch64 shared library, got: $(file "$SAMPLE_SO")" >&2
            exit 1
        fi
    fi
    fi
fi

DEVICES=()
if [[ "$TARGET_ARCH" == "x86_64" || "$TARGET_ARCH" == "all" ]]; then
    DEVICES+=(1080ti 2080ti 5060ti)
fi
if [[ "$TARGET_ARCH" == "aarch64" || "$TARGET_ARCH" == "all" ]]; then
    DEVICES+=(gb10)
fi

echo "=== Training $APP_NAME pretrained='$WEIGHTS_NAME' on headnode for devices: ${DEVICES[*]} ==="
for dev in "${DEVICES[@]}"; do
    echo "--- Training $APP_NAME $dev / pretrained=$WEIGHTS_NAME ---"
    "$TRAIN_PYTHON" "$SCRIPT_DIR/train_local.py" \
        --app "$APP_NAME" \
        --device "$dev" \
        --pretrained "$PRETRAINED" \
        --seed "$SEED" \
        --exclude-percent "$EXCLUDE_PERCENT" \
        --exclude-seed "$EXCLUDE_SEED" \
        --output-dir "$APP_DIR/weights/$dev/$WEIGHTS_NAME"
done

echo
echo "Cluster setup complete under $BASE_DIR"
echo "  weights: $APP_DIR/weights/<device>/$WEIGHTS_NAME/pretrained-$PRETRAINED.joblib"
if [[ "$APP" == "llama" ]]; then
    echo "  gguf:    $GGUF_PATH"
fi
echo "  submit:  ./active-sampling/student-cluster/submit.sh --app $APP --device <dev> --pretrained $PRETRAINED$EXCLUDE_ARGS --model <arch>"
