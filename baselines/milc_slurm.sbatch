#!/usr/bin/env bash
#SBATCH --job-name=milc-baseline
#SBATCH --account=dphpc
#SBATCH --time=03:00:00
#SBATCH --output=milc-baseline-%j.out
#
# MILC baselines on one student-cluster GPU (baselines/milc_baseline.py): QUDA is built once, then every variant is
# built with MILC's Makefile and benchmarked like the campaign runs. Submit from the repository root:
#
#   sbatch --gpus=gb10:1 --output=/scratch/users/$USER/milc-baselines/logs/%j.out \
#       baselines/milc_slurm.sbatch gb10 official llm_baseline/GPT_6.2_Medium/milc/nvidia-gb10.json
#
# Uses the toolchain of the MILC active-sampling jobs (active-sampling/student-cluster/env-active-sampling.sh:
# clang 22.1.8, CMake 3.31.6, Ninja, cuda/12.8 on x86, cuda/13.1 on GB10) and the shared MILC/QUDA checkouts,
# lattices and QUDA downloads in $MILC_SHARED. Results: $OUTPUT_ROOT (default /scratch/users/$USER/milc-baselines).
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

DEVICE="${1:?usage: milc_slurm.sbatch <1080ti|2080ti|5060ti|gb10> <variant>...}"
shift
(( $# > 0 )) || die "no variants given ('official' and/or llm_baseline JSON files)"
case "$DEVICE" in
    1080ti) EXPECTED_GPU="1080 Ti" ;;
    2080ti) EXPECTED_GPU="2080 Ti" ;;
    5060ti) EXPECTED_GPU="5060 Ti" ;;
    gb10) EXPECTED_GPU="GB10" ;;
    *) die "unsupported device '$DEVICE'" ;;
esac

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
[[ -f "$REPO_DIR/baselines/milc_baseline.py" ]] || die "run from the repository root or set REPO_DIR"
source "$REPO_DIR/active-sampling/student-cluster/env-active-sampling.sh"

MILC_SHARED="${MILC_SHARED:-/scratch/users/tlemagnan/milc-campaign}"
export MILC_SRC="$MILC_SHARED/src/milc_qcd" QUDA_SRC="$MILC_SHARED/src/quda" MILC_DATA="$MILC_SHARED/data"
for required in "$MILC_SRC/Makefile" "$QUDA_SRC/CMakeLists.txt" "$MILC_DATA/lattice.l16161616" "$MILC_SHARED/cpm-cache"; do
    [[ -r "$required" ]] || die "missing shared MILC input: $required"
done
OUTPUT_ROOT="${OUTPUT_ROOT:-/scratch/users/$USER/milc-baselines}"
JOB_TMP="/tmp/${USER}-milc-baseline-${SLURM_JOB_ID:-$$}"
mkdir -p "$JOB_TMP" "$OUTPUT_ROOT"
trap 'rm -rf -- "$JOB_TMP"' EXIT
cp -r "$MILC_SHARED/cpm-cache" "$JOB_TMP/cpm-cache"   # CPM needs a writable cache
export CPM_SOURCE_CACHE="$JOB_TMP/cpm-cache"

echo "job_id=${SLURM_JOB_ID:-local} node=$(hostname) cpus=$(nproc) device=$DEVICE start=$(date -Is)"
echo "milc=$(git -C "$MILC_SRC" rev-parse --short HEAD) quda=$(git -C "$QUDA_SRC" rev-parse --short HEAD) variants=$*"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$EXPECTED_GPU" \
    || die "allocated GPU does not match '$EXPECTED_GPU'"
clang --version | head -1
nvcc --version | tail -1
[[ "$DEVICE" == "gb10" ]] && { /usr/bin/drop-caches 2>/dev/null || true; }

cd "$REPO_DIR"
python3 baselines/milc_baseline.py --name "$DEVICE" --work "$JOB_TMP/work" --output-root "$OUTPUT_ROOT" "$@"
