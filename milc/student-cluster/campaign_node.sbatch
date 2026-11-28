#!/bin/bash
#SBATCH --job-name=milc-gpu
#SBATCH --output=milc-gpu-%x-%j.out
# MILC + QUDA GPU campaign on one GPU of the student cluster, clang 22.1.8 for MILC, QUDA host code and
# QUDA CUDA kernels. Submit with submit_milc.sh (sets account, GPU type, time limit and log path).
# Usage: campaign_node.sbatch <hw> <total> [test]
#   hw     1080ti | 2080ti | 5060ti | gb10   -> catalog milc/flags-<hw>-clang.json, GPU arch
#   total  sweep + random measurements wanted (e.g. 120): random count = total - sweep size
#   test   only one baseline build + benchmark (smoke test), results in <hw>-gpu-test
# Steps: 1. sweep (baseline + each option alone)  2. random (harmonic toggle sampler, seed 20261021,
#   --min-flags 1)  3. baseline x2 (drift check). Every configuration builds QUDA and MILC from scratch.
# Benchmark: su3_rhmd_hisq on a thermalized 16^4 lattice, 1 trajectory of 10 MD steps, 1 warmup run
# (QUDA autotuning) + 3 measured runs. Resumable: resubmit the same command after the 24 h limit;
# finished steps are skipped. Results: /scratch/users/$USER/milc-gpu/results/<hw>-gpu-{sweep,random,baseline}.
set -o pipefail
HW=${1:?hw}; TOTAL=${2:?total}; MODE=${3:-campaign}
case $HW in
    1080ti) ARCH=sm_61; GPU="GTX 1080 Ti";; 2080ti) ARCH=sm_75; GPU="RTX 2080 Ti";;
    5060ti) ARCH=sm_120; GPU="RTX 5060 Ti";; gb10) ARCH=sm_121; GPU="GB10";;
    *) echo "unknown hw $HW"; exit 2;;
esac
S=/scratch/users/tlemagnan/milc-campaign
source $S/env-milc-node.sh
W=/scratch/users/$USER/milc-gpu; R=$W/results; mkdir -p $R
TMP=/tmp/$USER-milc-$SLURM_JOB_ID; BUILD=$TMP/build; mkdir -p $BUILD
# Readable for the teammate collecting the results (directory traversal only on the scratch root). At the
# start, so runs can be followed live (new files are world-readable with the default umask 022), and again at the end.
share() { chmod o+x /scratch/users/$USER 2>/dev/null; chmod -R o+rX $W 2>/dev/null; }
share; trap "share; rm -rf $TMP" EXIT
export QUDA_CACHE=$TMP/quda                            # every configuration builds QUDA fresh; installs deleted
cp -r $S/cpm-cache $TMP/cpm-cache && export CPM_SOURCE_CACHE=$TMP/cpm-cache   # CPM wants a writable cache
# Physical cores among the CPUs this job may use (lscpu alone lists the whole node).
CORES=$(python3 -c "import os, subprocess; core = dict(l.split(',') for l in subprocess.check_output(
    ['lscpu', '-p=CPU,CORE'], text=True).splitlines() if not l.startswith('#'))
print(len({core[str(c)] for c in os.sched_getaffinity(0)}))")
COMMON=(--arch $ARCH --lattice 16 --build-dir $BUILD --workers $(nproc) --threads $CORES --steps 10 --warmup 1
        --repetitions 3)
FLAGS=(--flags-file $S/milc/flags-$HW-clang.json)
echo "node $(hostname), $(nproc) CPUs ($CORES cores), hw $HW, total $TOTAL, $MODE, start $(date)"
lscpu | grep "Model name"; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
clang++ --version | head -1; nvcc --version | tail -1
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$GPU" || { echo "this node has no $GPU"; exit 2; }
cd $S/milc
export PYTHONDONTWRITEBYTECODE=1
dry() {  # <mode> <dir> [args] -> "<configurations> <saved records>"
    local n; n=$(python3 milc_gpu_bench-random.py $1 "${@:3}" "${COMMON[@]}" "${FLAGS[@]}" --results-dir $2 --dry-run | awk "NR==1")
    echo "${n#*: }" | awk '{print $1}'
}
records() { python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1 2>/dev/null || echo 0; }
baseline() {  # <dir> <count wanted>: sweep entry 0, built and measured on its own
    mkdir -p $1
    local C; C=$(python3 milc_gpu_bench-random.py sweep "${COMMON[@]}" "${FLAGS[@]}" --results-dir $TMP/dry --dry-run \
        | tail -n +2 | python3 -c "import json,sys; print(json.dumps(json.load(sys.stdin)[0]['config']))")
    local sys=$(ls $R/$HW-gpu-sweep/host-system-cuda-*.json $1/host-system-cuda-*.json 2>/dev/null | head -1)
    if [ -z "$sys" ]; then  # no runner ran yet (smoke test): write it like the runner does
        python3 - $1 <<'PY'
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("r", "milc_gpu_bench-random.py"); r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
arch, feats = r.cpu_info(); name, cap, driver, mem = r.gpu_info()
model = next((l.partition(":")[2].strip() for l in r.subprocess.check_output(["lscpu"], text=True).splitlines()
              if l.lower().startswith("model name")), "")
r.save_json(Path(sys.argv[1]) / f"host-system-cuda-{str(cap).replace('.', '')}.json", {
    "CPU Info": {"Architecture": arch, "Model Name": model, "Flags": sorted(feats)},
    "Compilers": {"c": {"clang": "installed"}, "cxx": {"clang++": "installed"}},
    "GPU Backends": {"Cuda": {"version": "enabled"}},
    "Accelerators": {"Accelerators": {"nvidia": [{"gpu": "CUDA device", "compute_cap": cap}]}},
    "GPU": {"name": name, "driver": driver, "memory": mem}})
PY
        sys=$(ls $1/host-system-cuda-*.json | head -1)
    fi
    local have; have=$(ls -d $1/2026* 2>/dev/null | wc -l)
    for i in $(seq $((have + 1)) $2); do
        python3 milc_gpu_bench-profile.py --results-dir $1 --system-info $sys --config "$C" "${COMMON[@]}" | tail -2
    done
}
if [ "$MODE" = test ]; then
    echo "=== smoke test $(date)"; baseline $R/$HW-gpu-test 1
    python3 -c "import json,glob; d=sorted(glob.glob('$R/$HW-gpu-test/2026*'))[-1]; b=json.load(open(d+'/build.json')); \
print(b['status'], 'quda build', b.get('quda',{}).get('build_time_seconds'), 's, gpu code', b.get('quda',{}).get('gpu_code'), b.get('error',''))"
    cat $R/$HW-gpu-test/2026*/benchmark.json 2>/dev/null | tail -c 600; echo; echo "done $(date)"; exit 0
fi
for step in sweep random; do
    D=$R/$HW-gpu-$step; ARGS=()
    if [ $step = random ]; then
        COUNT=$(( TOTAL - $(dry sweep $TMP/dry0) )); [ $COUNT -gt 0 ] || continue
        ARGS=(--count $COUNT --min-flags 1)
    fi
    N=$(dry $step $D "${ARGS[@]}")
    echo "=== $step: $N configurations, $(records $D/$step-executions.json) recorded $(date)"
    [ "$(records $D/$step-executions.json)" -ge "$N" ] && continue   # finished (failed entries are not retried)
    python3 milc_gpu_bench-random.py $step "${ARGS[@]}" "${COMMON[@]}" "${FLAGS[@]}" --results-dir $D --skip-failed \
        | grep --line-buffered -E "^(sweep|random|Execution|Retrying|Results|Failed)"
done
echo "=== baseline end $(date)"; baseline $R/$HW-gpu-baseline 2
echo "done $(date)"
