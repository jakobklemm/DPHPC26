# Toolchain and Python environment for llama.cpp CUDA active sampling on the ETH student cluster.
# Sourced by active_sampling.sbatch on compute nodes (no external package installation at runtime).

. /etc/profile.d/modules.sh

BASE_SCRATCH="${ACTIVE_SAMPLING_BASE:-/scratch/users/$USER/active-sampling}"
ARCH="$(uname -m)"

case "$ARCH" in
    aarch64)
        module load cuda/13.1
        export CUDA_HOME=/cluster/data/cuda/aarch64/13.1.1
        LLVM_DIR=/scratch/users/tlemagnan/clang-cuda-test/LLVM-22.1.8-Linux-ARM64
        TOOLS_DIR=/scratch/users/tlemagnan/milc-campaign/arm-bin
        LIBOMP_DIR="$LLVM_DIR/lib/aarch64-unknown-linux-gnu"
        VENV_DIR="${ACTIVE_SAMPLING_VENV_ARM64:-$BASE_SCRATCH/venv-aarch64}"
        ;;
    x86_64)
        module load cuda/12.8
        export CUDA_HOME=/cluster/data/cuda/x86_64/12.8
        LLVM_DIR=/scratch/users/tlemagnan/clang-cuda-test/LLVM-22.1.8-Linux-X64
        TOOLS_DIR=/scratch/users/tlemagnan/milc-campaign/bin
        LIBOMP_DIR="$LLVM_DIR/lib/x86_64-unknown-linux-gnu"
        VENV_DIR="${ACTIVE_SAMPLING_VENV_X86:-$BASE_SCRATCH/venv-x86_64}"
        ;;
    *)
        echo "env-active-sampling.sh: unsupported architecture '$ARCH'" >&2
        return 1 2>/dev/null || exit 1
        ;;
esac

export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$LLVM_DIR/bin:$TOOLS_DIR:$PATH"
# cuda/12.8 module adds a non-existent lib/ directory; libcudart lives in lib64/
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LIBOMP_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=safe.directory
export GIT_CONFIG_VALUE_0='*'

for required in "$VENV_DIR/bin/python3" "$LLVM_DIR/bin/clang++" "$TOOLS_DIR/cmake" "$CUDACXX"; do
    if [[ ! -x "$required" ]]; then
        echo "env-active-sampling.sh: missing required executable: $required" >&2
        echo "Run active-sampling/student-cluster/setup_cluster.sh on the login node first." >&2
        return 1 2>/dev/null || exit 1
    fi
done
