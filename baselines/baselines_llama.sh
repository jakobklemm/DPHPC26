#!/usr/bin/env bash
set -euo pipefail

mode=local
build_mode=
device=
slurm_device=
work=
recommended_cmake=
recommended_compiler=
gguf_path="${GGUF_PATH:-/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf}"
account="${ACCOUNT:-dphpc}"
time_limit=
log_dir=
dry_run=false

usage() {
    cat <<'EOF'
Usage:
  baselines_llama.sh <--baseline|--custom> [--local] [--device cpu|gpu] [options]
  baselines_llama.sh <--baseline|--custom> --slurm <1080ti|2080ti|5060ti|gb10> [options]

Build mode (required):
  --baseline              Official llama.cpp default build (no custom flags)
  --custom                Exact flags build using --cmake-flags / --compiler-flags

Execution modes:
  --local                 Run locally on the current machine (default)
  --slurm DEV             Submit a Slurm job on the student cluster for DEV
                          (1080ti, 2080ti, 5060ti, or gb10)

Options:
  --device cpu|gpu        Backend for local runs (default: cpu)
  --workdir PATH          Working directory for llama.cpp build and model
  --cmake-flags STRING    CMake flags passed 1:1 to cmake (requires --custom)
  --compiler-flags STRING C/C++ compiler flags passed 1:1 via CMAKE_C/CXX_FLAGS (requires --custom)
  --gguf-path PATH        Path to existing GGUF model (default: shared cluster GGUF if readable)
  --account NAME          Slurm account (default: $ACCOUNT or dphpc)
  --time HH:MM:SS         Slurm time limit (default: 02:00:00)
  --log-dir DIR           Slurm log directory (default: /scratch/users/$USER/baselines/logs)
  --dry-run               Print the sbatch command without submitting (Slurm mode)
  -h, --help              Show this help
EOF
}

die() {
    echo "baselines_llama.sh: $*" >&2
    exit 1
}

is_slurm_device() {
    case "$1" in
        1080ti|2080ti|5060ti|gb10) return 0 ;;
        *) return 1 ;;
    esac
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --baseline)
            [[ -z $build_mode || $build_mode == baseline ]] || die "--baseline and --custom are mutually exclusive"
            build_mode=baseline
            shift
            ;;
        --custom)
            [[ -z $build_mode || $build_mode == custom ]] || die "--baseline and --custom are mutually exclusive"
            build_mode=custom
            shift
            ;;
        --local)
            mode=local
            shift
            ;;
        --slurm)
            mode=slurm
            [[ $# -ge 2 && $2 != -* ]] || die "Expected --slurm <1080ti|2080ti|5060ti|gb10>"
            is_slurm_device "$2" || die "invalid --slurm device '$2' (expected 1080ti, 2080ti, 5060ti, or gb10)"
            slurm_device=$2
            shift 2
            ;;
        --slurm-device)
            [[ $# -ge 2 ]] || die "Expected --slurm-device DEV"
            is_slurm_device "$2" || die "invalid --slurm-device '$2'"
            slurm_device=$2
            shift 2
            ;;
        --device)
            [[ $# -ge 2 && ( $2 == cpu || $2 == gpu ) ]] || die "Expected --device cpu|gpu"
            device=$2
            shift 2
            ;;
        --workdir)
            [[ $# -ge 2 && -n $2 ]] || die "Expected --workdir PATH"
            work=$2
            shift 2
            ;;
        --cmake-flags)
            [[ $# -ge 2 ]] || die "Expected --cmake-flags STRING"
            recommended_cmake=$2
            shift 2
            ;;
        --compiler-flags)
            [[ $# -ge 2 ]] || die "Expected --compiler-flags STRING"
            recommended_compiler=$2
            shift 2
            ;;
        --gguf-path)
            [[ $# -ge 2 && -n $2 ]] || die "Expected --gguf-path PATH"
            gguf_path=$2
            shift 2
            ;;
        --account)
            [[ $# -ge 2 && -n $2 ]] || die "Expected --account NAME"
            account=$2
            shift 2
            ;;
        --time)
            [[ $# -ge 2 && -n $2 ]] || die "Expected --time HH:MM:SS"
            time_limit=$2
            shift 2
            ;;
        --log-dir)
            [[ $# -ge 2 && -n $2 ]] || die "Expected --log-dir DIR"
            log_dir=$2
            shift 2
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 1
            ;;
    esac
done

locate_repo_dir() {
    local script_dir=""
    if [[ -n ${BASH_SOURCE[0]:-} ]]; then
        script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
    fi
    local candidate
    for candidate in \
        "${REPO_DIR:-}" \
        "${script_dir:+$script_dir/..}" \
        "${SLURM_SUBMIT_DIR:-}" \
        "${SLURM_SUBMIT_DIR:-}/.." \
        "/scratch/users/${USER:-}/dphpc26"
    do
        if [[ -n $candidate && -f $candidate/llama/clang-cuda.patch ]]; then
            (cd -- "$candidate" && pwd -P)
            return 0
        fi
    done
    return 1
}

REPO_DIR=$(locate_repo_dir) || die "could not locate repository root containing llama/clang-cuda.patch; set REPO_DIR"

case "$build_mode" in
    baseline)
        [[ -z $recommended_cmake && -z $recommended_compiler ]] \
            || die "--baseline cannot be combined with --cmake-flags or --compiler-flags (use --custom)"
        ;;
    custom)
        [[ -n $recommended_cmake || -n $recommended_compiler ]] \
            || die "--custom requires --cmake-flags and/or --compiler-flags"
        ;;
    *)
        die "specify either --baseline (official default build) or --custom (exact flags)"
        ;;
esac

if [[ $mode == slurm ]]; then
    [[ -z $device ]] || die "--device is only for --local mode; pass the GPU type directly to --slurm <1080ti|2080ti|5060ti|gb10>"

    time_limit="${time_limit:-02:00:00}"
    log_dir="${log_dir:-/scratch/users/$USER/baselines/logs}"
    script_path="$REPO_DIR/baselines/baselines_llama.sh"
    [[ -f $script_path ]] || die "cannot find $script_path"

    forward_args=(
        "--$build_mode"
        --local
        --device gpu
        --slurm-device "$slurm_device"
    )
    [[ -n $work ]] && forward_args+=(--workdir "$work")
    [[ -n $recommended_cmake ]] && forward_args+=(--cmake-flags "$recommended_cmake")
    [[ -n $recommended_compiler ]] && forward_args+=(--compiler-flags "$recommended_compiler")
    [[ -n $gguf_path ]] && forward_args+=(--gguf-path "$gguf_path")

    sbatch_cmd=(
        sbatch
        --account="$account"
        --gpus="${slurm_device}:1"
        --time="$time_limit"
        --job-name="baseline-llama-${slurm_device}"
        --output="$log_dir/baseline-llama-${slurm_device}-%j.out"
        --export="ALL,REPO_DIR=$REPO_DIR"
        "$script_path"
        "${forward_args[@]}"
    )

    if "$dry_run"; then
        printf '%q ' "${sbatch_cmd[@]}"
        echo
        exit 0
    fi

    mkdir -p -- "$log_dir"
    exec "${sbatch_cmd[@]}"
fi

# Local execution (including inside a Slurm allocation).
device="${device:-cpu}"
[[ $device == cpu || $device == gpu ]] || die "Expected --device cpu|gpu in local mode (got '$device')"

if [[ -n $slurm_device ]]; then
    case "$slurm_device" in
        1080ti) expected_gpu="1080 Ti"; expected_arch="x86_64" ;;
        2080ti) expected_gpu="2080 Ti"; expected_arch="x86_64" ;;
        5060ti) expected_gpu="5060 Ti"; expected_arch="x86_64" ;;
        gb10)   expected_gpu="GB10";    expected_arch="aarch64" ;;
    esac

    if [[ -f /etc/profile.d/modules.sh ]]; then
        # shellcheck disable=SC1091
        . /etc/profile.d/modules.sh
    fi
    actual_arch=$(uname -m)
    [[ $actual_arch == "$expected_arch" ]] || die "device '$slurm_device' expects arch '$expected_arch', got '$actual_arch'"

    if [[ $actual_arch == aarch64 ]]; then
        module load cuda/13.1
        export CUDA_HOME=/cluster/data/cuda/aarch64/13.1.1
        llvm_dir=/scratch/users/tlemagnan/clang-cuda-test/LLVM-22.1.8-Linux-ARM64
        tools_dir=/scratch/users/tlemagnan/milc-campaign/arm-bin
        libomp_dir="$llvm_dir/lib/aarch64-unknown-linux-gnu"
    else
        module load cuda/12.8
        export CUDA_HOME=/cluster/data/cuda/x86_64/12.8
        llvm_dir=/scratch/users/tlemagnan/clang-cuda-test/LLVM-22.1.8-Linux-X64
        tools_dir=/scratch/users/tlemagnan/milc-campaign/bin
        libomp_dir="$llvm_dir/lib/x86_64-unknown-linux-gnu"
    fi
    export CUDAToolkit_ROOT="$CUDA_HOME"
    export CUDACXX="$CUDA_HOME/bin/nvcc"
    export PATH="$llvm_dir/bin:$tools_dir:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$libomp_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

    nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$expected_gpu" \
        || die "allocated GPU does not match expected '$expected_gpu'"

    if [[ $slurm_device == gb10 ]]; then
        /usr/bin/drop-caches 2>/dev/null || true
    fi
fi

commit=922f53ed33365630999867c218fefef9a3d9fd22
patch_file="$REPO_DIR/llama/clang-cuda.patch"
model=qwen2.5-3b-instruct-q4_k_m.gguf

if [[ -z $work ]]; then
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
else
    mkdir -p -- "$work"
    work=$(cd -- "$work" && pwd -P)
fi

if [[ -e $work/llama.cpp ]]; then
    [[ -d $work/llama.cpp/.git && $(git -C "$work/llama.cpp" rev-parse HEAD) == "$commit" ]] || {
        echo "Existing llama.cpp checkout is not at $commit" >&2; exit 1;
    }
    if [[ -n $(git -C "$work/llama.cpp" status --porcelain) ]]; then
        git -C "$work/llama.cpp" apply --reverse --check "$patch_file" >/dev/null 2>&1 || {
            echo "Existing llama.cpp checkout has local changes" >&2; exit 1;
        }
    else
        git -C "$work/llama.cpp" apply "$patch_file"
    fi
else
    git init -q "$work/llama.cpp"
    git -C "$work/llama.cpp" remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C "$work/llama.cpp" fetch --depth 1 origin "$commit"
    git -C "$work/llama.cpp" checkout --detach "$commit"
    git -C "$work/llama.cpp" apply "$patch_file"
fi

grep -q 'CMAKE_CUDA_COMPILER_ID STREQUAL "Clang"' "$work/llama.cpp/ggml/src/ggml-cuda/CMakeLists.txt" \
    || die "clang-cuda.patch verification failed"

cmake_args=()
if [[ -n $recommended_cmake ]]; then
    read -r -a cmake_args <<< "$recommended_cmake"
fi
if [[ -n $recommended_compiler ]]; then
    cmake_args+=("-DCMAKE_C_FLAGS=$recommended_compiler" "-DCMAKE_CXX_FLAGS=$recommended_compiler")
fi

gpu_layers=0
if [[ $device == gpu ]]; then
    cmake_args+=(-DGGML_CUDA=ON)
    gpu_layers=99
fi

rm -rf -- "$work/llama.cpp/build/CMakeCache.txt" "$work/llama.cpp/build/CMakeFiles"
cmake -S "$work/llama.cpp" -B "$work/llama.cpp/build" "${cmake_args[@]}"
cmake --build "$work/llama.cpp/build" --config Release --target llama-bench --parallel

if [[ ! -s $work/$model ]]; then
    [[ ! -e $work/$model ]] || { echo "Existing model is empty: $work/$model" >&2; exit 1; }
    if [[ -n $gguf_path && -s $gguf_path && -r $gguf_path ]]; then
        ln -s -- "$gguf_path" "$work/$model"
    else
        download=$(mktemp "$work/.model.XXXXXX")
        if ! curl --fail --location --retry 3 -o "$download" \
            "https://dphpc.cdn.jeykey.net/$model"; then
            rm -f -- "$download"
            exit 1
        fi
        mv -- "$download" "$work/$model"
    fi
fi

"$work/llama.cpp/build/bin/llama-bench" -m "$work/$model" -ngl "$gpu_layers" -t "$(nproc)" -p 512 -n 128 -r 3 -o json
