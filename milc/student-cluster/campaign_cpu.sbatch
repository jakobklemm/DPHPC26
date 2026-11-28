#!/bin/bash
#SBATCH --job-name=milc-cpu
#SBATCH --account=dphpc_4gpu
#SBATCH --gpus=1080ti:1
#SBATCH --output=/scratch/users/tlemagnan/milc-campaign/jobs/logs/%x-%j.out
# MILC CPU campaign on a GTX 1080 Ti node (2x Xeon E5-2630 v4; the GPU is not used): the team runner
# (milc/milc_bench-random.py) unchanged, clang 18.1.3 as in milc/Dockerfile.cpu, 8^4 lattice, 10 MD steps,
# 5 repetitions. The cluster gives 2 CPUs per 1080 Ti job -> --threads 2 --workers 2 (team: 8 threads).
# Usage: sbatch -t HH:MM:SS campaign_cpu.sbatch <random-count>
#   1. baseline x2 (sweep entry 0, noise/drift check)  2. sweep  3. random <count>  4. baseline x2
# Resumable: resubmit the same command (fixed build path; runner skips completed entries).
set -o pipefail
M=/scratch/users/tlemagnan/milc-campaign
source $M/env-milc-cpu.sh
COUNT=${1:?random count}
R=$M/results
BUILD=/tmp/tlemagnan-milccpu-campaign/build; mkdir -p $BUILD; trap "rm -rf $(dirname $BUILD)" EXIT
echo "node $(hostname), $(nproc) CPUs, random $COUNT, start $(date)"; lscpu | grep "Model name"; clang --version | head -1
cd $M/milc
COMMON=(--build-dir $BUILD --workers 2 --threads 2 --steps 10 --repetitions 5)
# host snapshot in the runner's format (it keeps an existing one), so the baselines can use it too
mkdir -p $R/1080ti-cpu-sweep
[ -f $R/1080ti-cpu-sweep/host-system-cpu.json ] || python3 - $R/1080ti-cpu-sweep/host-system-cpu.json <<'EOF'
import json, sys, subprocess
sys.path.insert(0, ".")
import filter_milc_performance_flags as f
arch, feats = f.cpu_info()
model = next((l.partition(":")[2].strip() for l in subprocess.check_output(["lscpu"], text=True).splitlines()
              if l.lower().startswith("model name")), "")
json.dump({"CPU Info": {"Architecture": arch, "Model Name": model, "Flags": sorted(feats)},
           "Compilers": {"c": {"clang": "installed"}, "cxx": {"clang++": "installed"}},
           "GPU Backends": {}, "Accelerators": {"Accelerators": {}}}, open(sys.argv[1], "w"), indent=2)
EOF
baseline() {  # baseline <results-dir> <n>: n baseline builds, same host snapshot as the sweep
    mkdir -p $1
    C=$(python3 - <<'EOF'
import json, sys, importlib.util
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("r", "milc_bench-random.py"); r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
import filter_milc_performance_flags as f
arch, feats = f.cpu_info()
print(json.dumps(next(r.sweep_configurations(f.filter_catalog(json.load(open("flags.json")), arch, feats)))["config"]))
EOF
)
    have=$(ls -d $1/2026* 2>/dev/null | wc -l)
    for i in $(seq $((have + 1)) $2); do
        python3 milc_bench-profile.py --results-dir $1 --system-info $R/1080ti-cpu-sweep/host-system-cpu.json \
            --config "$C" "${COMMON[@]}" | tail -1
    done
}
echo "=== baseline start $(date)"; baseline $R/1080ti-cpu-baseline 2
echo "=== sweep $(date)"; python3 milc_bench-random.py sweep "${COMMON[@]}" --results-dir $R/1080ti-cpu-sweep | grep -E "^(sweep|Execution|Retrying|Results|Failed)"
echo "=== random $(date)"; python3 milc_bench-random.py random --count $COUNT "${COMMON[@]}" --results-dir $R/1080ti-cpu-random$COUNT | grep -E "^(random|Execution|Retrying|Results|Failed)"
echo "=== baseline end $(date)"; baseline $R/1080ti-cpu-baseline 4
echo "done $(date)"
