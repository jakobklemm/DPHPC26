#!/bin/bash
#SBATCH --job-name=gmx-gpu
#SBATCH --output=gmx-gpu-%x-%j.out
# GROMACS clang-CUDA campaign on one GPU of the student cluster: clang 22.1.8 compiles CPU and GPU code, so the
# cuda: flags reach the GPU kernels. Same benchmark as the 5060 Ti GROMACS clang runs (gromacs/results/5060ti-clang-*):
# water_0096.tpr, 50000 steps, GPU-resident, 1 warmup + 3 measured runs. Submit with submit_gromacs.sh.
# Usage: campaign_gromacs_node.sbatch <hw> <random-count> [test]
#   hw            2080ti -> catalog gromacs/flags-2080ti-clang.json, CUDA arch 75
#   random-count  random configurations after the sweep (harmonic toggle sampler, seed 20261021, --min-flags 1)
#   test          only one baseline build + benchmark (smoke test), results in <hw>-clang-test
# Steps: 1. sweep (baseline + each option alone)  2. random  3. baseline x2 (drift check).
# Resumable: resubmit after the 24 h limit; finished configurations are skipped (the build path is fixed
# because the runner stores it in <mode>-settings.json).
# Results: /scratch/users/$USER/gromacs-gpu/results/<hw>-clang-{sweep,random<count>,baseline}.
set -o pipefail
HW=${1:?hw}; COUNT=${2:?random count}; MODE=${3:-campaign}
case $HW in 2080ti) ARCH=75; GPU="RTX 2080 Ti";; *) echo "unknown hw $HW"; exit 2;; esac
source /scratch/users/tlemagnan/gromacs-shared/student-cluster/env-gromacs-node.sh
W=/scratch/users/$USER/gromacs-gpu; R=$W/results; mkdir -p $R
BUILD=/tmp/$USER-gmx-$HW-$MODE/build; mkdir -p $BUILD
# Readable for the teammate collecting the results (directory traversal only on the scratch root).
share() { chmod o+x /scratch/users/$USER 2>/dev/null; chmod -R o+rX $W 2>/dev/null; }
share; trap "share; rm -rf $(dirname $BUILD)" EXIT
# Physical cores among the CPUs this job may use (mdrun OpenMP threads); compile jobs use every CPU.
CORES=$(python3 -c "import os, subprocess; core = dict(l.split(',') for l in subprocess.check_output(
    ['lscpu', '-p=CPU,CORE'], text=True).splitlines() if not l.startswith('#'))
print(len({core[str(c)] for c in os.sched_getaffinity(0)}))")
FLAGS=$S/gromacs/flags-$HW-clang.json
COMMON=(--device cuda --cuda-compiler clang --cccl $CCCL_DIR --flags-file $FLAGS --no-profile
        --source $G/gromacs-src --fftw $G/fftw-3.3.10.tar.gz --tpr $G/inputs/water_0096.tpr --nsteps 50000
        --warmup 1 --repetitions 3 --workers $(nproc) --threads $CORES --build-dir $BUILD)
echo "node $(hostname), $(nproc) CPUs ($CORES cores), hw $HW, random $COUNT, $MODE, start $(date)"
lscpu | grep "Model name"; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
clang++ --version | head -1; cmake --version | head -1; nvcc --version | tail -1
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$GPU" || { echo "this node has no $GPU"; exit 2; }
cd $S/gromacs
export PYTHONDONTWRITEBYTECODE=1
baseline() {  # <dir> <count wanted> <host snapshot>: sweep entry 0, built and measured on its own
    mkdir -p $1
    local have; have=$(ls -d $1/2026* 2>/dev/null | wc -l)
    mapfile -t ARGS < <(python3 $S/student-cluster/baseline_args.py $FLAGS $ARCH)
    for i in $(seq $((have + 1)) $2); do
        python3 gromacs_gpu_bench-profile.py "${COMMON[@]}" --results-dir $1 ${3:+--system-info $3} "${ARGS[@]}" | tail -3
    done
}
if [ "$MODE" = test ]; then
    echo "=== plan sizes on this node"
    for m in sweep "random --count $COUNT --min-flags 1"; do
        python3 gromacs_gpu_bench-random.py $m --cuda-arch $ARCH "${COMMON[@]}" --results-dir $R/$HW-clang-dry --dry-run | awk "NR==1"
    done; rm -rf $R/$HW-clang-dry
    echo "=== smoke test $(date)"; baseline $R/$HW-clang-test 1
    python3 -c "import json,glob; d=sorted(glob.glob('$R/$HW-clang-test/2026*'))[-1]; b=json.load(open(d+'/build.json')); \
print(b.get('status'), 'build', b.get('build_time_seconds'), 's', b.get('error',''))"
    cat $R/$HW-clang-test/2026*/benchmark.json 2>/dev/null | python3 -c "import json,sys; m=json.load(sys.stdin); \
print('ns/day mean', m.get('mean'), 'runs', [r.get('value') for r in m.get('runs', [])])" 2>/dev/null
    echo "done $(date)"; exit 0
fi
echo "=== sweep $(date)"
python3 gromacs_gpu_bench-random.py sweep --cuda-arch $ARCH "${COMMON[@]}" --results-dir $R/$HW-clang-sweep \
    | grep --line-buffered -E "^(sweep|Execution|Retrying|Results|Failed|Run directory)"
echo "=== random $COUNT $(date)"
python3 gromacs_gpu_bench-random.py random --count $COUNT --min-flags 1 --cuda-arch $ARCH "${COMMON[@]}" \
    --results-dir $R/$HW-clang-random$COUNT | grep --line-buffered -E "^(random|Execution|Retrying|Results|Failed|Run directory)"
echo "=== baseline end $(date)"
baseline $R/$HW-clang-baseline 2 $R/$HW-clang-sweep/host-system-cuda-$ARCH.json
echo "done $(date)"
