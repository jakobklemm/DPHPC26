#!/bin/sh
set -eu

usage() {
    cat <<'EOF'
Usage: sh cpu_measurement_scirpt/run.sh --app milc|gromacs [--mode sweep|random|both]
       [--count N] [--threads N] [--workers N] [--resume]
       sh cpu_measurement_scirpt/run.sh --app milc|gromacs --stop

Default mode: both (sweep, then random). Default random count: 50.
--stop lets the active configuration finish and saves its result.
--resume uses the same mode, count, threads and workers as the original command.
EOF
}

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

positive_int() {
    case "$2" in
        ''|0*|*[!0-9]*) die "$1 needs a positive integer" ;;
    esac
}

app=''
mode=both
count=''
threads=''
workers=''
action=start
while [ "$#" -gt 0 ]; do
    case "$1" in
        --app|--mode|--count|--threads|--workers)
            [ "$#" -ge 2 ] || die "$1 needs a value"
            case "$1" in
                --app) app=$2 ;;
                --mode) mode=$2 ;;
                --count) positive_int "$1" "$2"; count=$2 ;;
                --threads) positive_int "$1" "$2"; threads=$2 ;;
                --workers) positive_int "$1" "$2"; workers=$2 ;;
            esac
            shift 2 ;;
        --stop|--resume)
            [ "$action" = start ] || die "Use one of --stop and --resume"
            action=${1#--}
            shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument $1. See --help." ;;
    esac
done
case "$app" in
    milc|gromacs) ;;
    *) die "Select --app milc or --app gromacs" ;;
esac
case "$mode" in
    sweep|random|both) ;;
    *) die "Select --mode sweep, random or both" ;;
esac
[ "$mode" != sweep ] || [ -z "$count" ] || die "--count requires random or both"
count=${count:-50}

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
hostname=$(hostname -s)
host=$(printf '%s' "$hostname" | LC_ALL=C tr -c 'A-Za-z0-9_.-' '_')
state="$root/output/cpu-measurements/$host"
work="$state/$app"
stop_file="$work/stop"
if [ "$action" = stop ]; then
    [ -d "$work" ] || die "No $app campaign has started on this host"
    : > "$stop_file"
    printf 'Stop requested for %s. The active configuration can finish.\n' "$app"
    exit 0
fi

require_tools() {
    for tool do
        command -v "$tool" >/dev/null || die "Required tool missing from PATH: $tool"
    done
}

require_tools python3
mkdir -p "$state"
# flock applies to the open descriptor shared with the launcher and releases when it exits.
exec 9>>"$state/.lock"
python3 - <<'PY'
import fcntl

try:
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("A CPU measurement campaign is already running in this checkout on this host")
PY
mkdir -p "$work"
if [ "$action" = resume ]; then
    rm -f -- "$stop_file"
elif [ -f "$stop_file" ]; then
    die "$app is stopped. Repeat the launch command with --resume."
fi

require_tools git cmake clang clang++
os=$(uname -s)
case "$os" in
    Darwin|Linux) ;;
    *) die "CPU measurements require Linux or macOS" ;;
esac
if [ "$os" = Darwin ] && [ -z "${OpenMP_ROOT:-}" ]; then
    require_tools brew
    OpenMP_ROOT=$(brew --prefix libomp)
    [ -d "$OpenMP_ROOT" ] || die "Install libomp or set OpenMP_ROOT to its installation directory"
    export OpenMP_ROOT
fi
if [ -z "$threads" ]; then
    if [ "$os" = Darwin ]; then
        threads=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null ||
            sysctl -n hw.physicalcpu 2>/dev/null) ||
            die "Could not detect physical CPU cores. Set --threads explicitly."
    else
        threads=$(python3 - <<'PY'
import os
from pathlib import Path

cores = set()
for cpu in os.sched_getaffinity(0):
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    cores.add(siblings.read_text().strip() if siblings.is_file() else str(cpu))
print(min(len(cores), int(os.environ.get("SLURM_CPUS_PER_TASK", len(cores)))))
PY
)
    fi
fi
if [ -z "$workers" ]; then
    workers=4
    if [ "$threads" -lt "$workers" ]; then
        workers=$threads
    fi
fi

stop_if_requested() {
    if [ -f "$stop_file" ]; then
        printf 'Stopped %s. Repeat the launch command with --resume.\n' "$app"
        exit 0
    fi
}

checkout() {
    url=$1 revision=$2
    if [ ! -e "$source" ]; then
        (
            printf 'Fetching %s at %s\n' "$app" "$revision"
            staging=$(mktemp -d "$work/.source.XXXXXX")
            trap 'rm -rf -- "$staging"' 0
            git init -q "$staging"
            git -C "$staging" fetch -q --depth 1 "$url" "$revision"
            git -C "$staging" checkout -q --detach FETCH_HEAD
            [ "$(git -C "$staging" rev-parse HEAD)" = "$revision" ] || exit 1
            mv -- "$staging" "$source"
        )
    fi
    [ -d "$source/.git" ] &&
        [ "$(git -C "$source" rev-parse HEAD)" = "$revision" ] ||
        die "Source checkout $source must be at $revision"
    source_changes=$(git -C "$source" status --porcelain)
    [ -z "$source_changes" ] || die "Source checkout has local changes: $source"
    stop_if_requested
}

build="$work/build"
inputs="$work/inputs"
mkdir -p "$inputs"
case "$app" in
    milc)
        require_tools ninja
        if [ "$os" = Linux ]; then
            require_tools lscpu ld.lld llvm-objdump
            LLVM_BIN=${LLVM_BIN:-$(dirname -- "$(command -v llvm-ar || die "Set LLVM_BIN or install llvm-ar")")}
            [ -x "$LLVM_BIN/llvm-ar" ] && [ -x "$LLVM_BIN/llvm-ranlib" ] ||
                die "LLVM_BIN must contain llvm-ar and llvm-ranlib"
            export LLVM_BIN
        fi
        source="$work/milc-src"
        checkout https://github.com/milc-qcd/milc_qcd.git 551dc47950876bda2ff784dde86eff0d861b6997
        export MILC_SRC="$source" MILC_DATA="$inputs"
        if [ ! -s "$MILC_DATA/lattice.l8888" ]; then
            CMAKE_BUILD_PARALLEL_LEVEL="$workers" python3 "$root/milc/make_lattice.py"
        fi
        runner="$root/milc/milc_bench-random.py"
        set -- --steps 10 --repetitions 5
        ;;
    gromacs)
        require_tools bash curl make tar
        source="$work/gromacs-src"
        # v2026.4, the release used by the existing CPU campaign.
        checkout https://github.com/gromacs/gromacs.git 6c69f720aa7378fddfee67f99d51aff21ccfb0a2
        fftw="$inputs/fftw-3.3.10.tar.gz"
        if [ ! -f "$fftw" ]; then
            curl -fsSL https://www.fftw.org/fftw-3.3.10.tar.gz -o "$fftw.part"
        fi
        fftw_archive=$fftw
        [ -f "$fftw" ] || fftw_archive="$fftw.part"
        python3 - "$fftw_archive" <<'PY'
import hashlib
import sys
from pathlib import Path

if hashlib.md5(Path(sys.argv[1]).read_bytes()).hexdigest() != "8ccbf6a5ea78a16dbc3e1306e234cc5c":
    raise SystemExit(f"FFTW 3.3.10 checksum mismatch: {sys.argv[1]}")
PY
        [ "$fftw_archive" = "$fftw" ] || mv -- "$fftw_archive" "$fftw"
        stop_if_requested

        tpr="$inputs/water_0048.tpr"
        if [ ! -s "$tpr" ]; then
            python3 "$root/gromacs/gromacs_gpu_bench-profile.py" --build-only --no-profile \
                --device cpu --source "$source" --fftw "$fftw" --tpr "$tpr" \
                --cmake-arg GMX_GPU=OFF --cmake-arg GMX_FFT_LIBRARY=fftpack \
                --workers "$workers" --build-dir "$build" --results-dir "$inputs/setup"
            staging="$inputs/setup/water_0048.tpr"
            GMX_MAXBACKUP=-1 GROMACS_DOWNLOAD_DIR="$inputs/download" \
                bash "$root/gromacs/prepare_input.sh" "$build/bin/gmx" 0048 "$staging"
            mv -- "$staging.info" "$tpr.info"
            mv -- "$staging.sha256" "$tpr.sha256"
            mv -- "$staging" "$tpr"
        fi
        runner="$root/gromacs/gromacs_gpu_bench-random.py"
        set -- --device cpu --no-profile --source "$source" --fftw "$fftw" --tpr "$tpr" \
            --nsteps 2000 --warmup 1 --repetitions 3
        ;;
esac

stop_if_requested
set -- "$@" --workers "$workers" --threads "$threads" --build-dir "$build" --stop-file "$stop_file"
printf 'Results directory: %s\n' "$work/results"
if [ "$mode" != random ]; then
    python3 "$runner" sweep --results-dir "$work/results/sweep" "$@"
    stop_if_requested
fi
if [ "$mode" != sweep ]; then
    # The CPU GROMACS campaign excludes random redraws of the unmodified baseline.
    [ "$app" != gromacs ] || set -- "$@" --min-flags 1
    python3 "$runner" random --count "$count" --results-dir "$work/results/random-$count" "$@"
    stop_if_requested
fi
