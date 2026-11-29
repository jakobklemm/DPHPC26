#!/bin/bash
#SBATCH --job-name=milc-gpu
#SBATCH --account=dphpc_4gpu
#SBATCH --gpus=1080ti:1
#SBATCH --output=/scratch/users/tlemagnan/milc-campaign/jobs/logs/%x-%j.out
# MILC + QUDA GPU campaign on one GTX 1080 Ti (sm_61, host 2x Xeon E5-2630 v4, 2 CPUs per job):
# clang 22.1.8 compiles MILC, QUDA host code and QUDA CUDA kernels (CUDA 12.8), catalog
# milc/flags-1080ti-clang.json. Benchmark: su3_rhmd_hisq, 16^4 thermalized lattice, 1 trajectory of
# 10 MD steps, 1 warmup (QUDA autotuning) + 3 measured runs, 2 OpenMP threads.
# Usage: sbatch -t HH:MM:SS campaign_gpu.sbatch <random-count> [random-results-name] [random runner args...]
#   e.g. resume with fewer entries, without the 2.3 h cuda no-inline builds (budget, 2026-11-29):
#   campaign_gpu.sbatch 50 1080ti-gpu-random60 --skip-config cuda:-finline-functions=-fno-inline-functions
#   1. sweep  2. random <count> --min-flags 1  3. baseline x2 (drift check; reuses the baseline QUDA)
# QUDA builds (~30 min on 2 cores) are cached per QUDA configuration in $M/quda-cache and reused.
# Resumable: resubmit the same command (the cluster caps jobs at 24 h). A finished sweep is skipped.
# Catalog rules added after the sweep ran (it still has those configurations, recorded as failed):
#   GPU_GA=ON + GPU_GF=OFF does not link (MILC CMake compiles gauge_action_imp_gpu.c only with GPU_GF),
#   GPU_FF=OFF aborts in QUDA ("t_boundary does not match -1 1", CPU force with GPU links).
set -o pipefail
M=/scratch/users/tlemagnan/milc-campaign
source $M/env-milc-gpu.sh
export QUDA_CACHE=$M/quda-cache
COUNT=${1:?random count}; RNAME=${2:-1080ti-gpu-random$COUNT}; EXTRA=("${@:3}")
R=$M/results
BUILD=/tmp/tlemagnan-milcgpu-campaign/build; mkdir -p $BUILD; trap "rm -rf $(dirname $BUILD)" EXIT
echo "node $(hostname), $(nproc) CPUs, random $COUNT, start $(date)"; lscpu | grep "Model name"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader; clang++ --version | head -1
[ -f $MILC_DATA/lattice.l16161616 ] || { echo "missing 16^4 lattice"; exit 1; }
cd $M/milc
COMMON=(--arch sm_61 --lattice 16 --build-dir $BUILD --workers 2 --threads 2 --steps 10 --warmup 1 --repetitions 3)
echo "=== sweep $(date)"
[ "$(python3 -c "import json; print(len(json.load(open('$R/1080ti-gpu-sweep/sweep-executions.json'))))" 2>/dev/null)" = 42 ] ||
python3 milc_gpu_bench-random.py sweep "${COMMON[@]}" --results-dir $R/1080ti-gpu-sweep \
    | grep --line-buffered -E "^(sweep|Execution|Retrying|Results|Failed|# reusing)"
echo "=== random $(date)"
python3 milc_gpu_bench-random.py random --count $COUNT --min-flags 1 "${COMMON[@]}" --results-dir $R/$RNAME "${EXTRA[@]}" \
    | grep --line-buffered -E "^(random|Execution|Retrying|Skipping|Results|Failed|# reusing)"
echo "=== baseline end $(date)"
mkdir -p $R/1080ti-gpu-baseline
# baseline = sweep entry 0 (dry run in an empty dir: the sweep list may predate catalog changes)
C=$(python3 milc_gpu_bench-random.py sweep "${COMMON[@]}" --results-dir /tmp/tlemagnan-milc-dry-$SLURM_JOB_ID --dry-run | tail -n +2 \
    | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)[0]['config']))")
have=$(ls -d $R/1080ti-gpu-baseline/2026* 2>/dev/null | wc -l)
for i in $(seq $((have + 1)) 2); do
    python3 milc_gpu_bench-profile.py --results-dir $R/1080ti-gpu-baseline --system-info $R/1080ti-gpu-sweep/host-system-cuda-61.json \
        --config "$C" "${COMMON[@]}" | tail -1
done
echo "done $(date)"
