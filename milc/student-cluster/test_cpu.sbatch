#!/bin/bash
#SBATCH --job-name=milc-cpu-test
#SBATCH --account=dphpc_4gpu
#SBATCH --gpus=1080ti:1
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/users/tlemagnan/milc-campaign/jobs/logs/%x-%j.out
# MILC CPU test on a GTX 1080 Ti node (2x Xeon E5-2630 v4), team setup without Docker.
# The cluster gives 2 CPUs per 1080 Ti (and moves CPU-only jobs to these nodes too), so 2 threads.
#
# Ubuntu clang 18.1.3 (as in milc/Dockerfile.cpu), MILC 551dc479, 8^4 lattice from make_lattice.py.
# 1. make the lattice (once), 2. two baseline builds (sweep entry 0) + one -O1 build, 2 threads.
set -o pipefail
M=/scratch/users/tlemagnan/milc-campaign
source $M/env-milc-cpu.sh
echo "node $(hostname), $(nproc) CPUs, start $(date)"; lscpu | grep "Model name"; clang --version | head -1
cd $M/milc
[ -f $MILC_DATA/lattice.l8888 ] || python3 make_lattice.py > $M/jobs/logs/make_lattice-$SLURM_JOB_ID.log 2>&1 \
    || { echo "make_lattice failed"; tail -20 $M/jobs/logs/make_lattice-$SLURM_JOB_ID.log; exit 1; }
ls -l $MILC_DATA/lattice.l8888; sha256sum $MILC_DATA/lattice.l8888
OUT=$M/results/test-cpu-$SLURM_JOB_ID; mkdir -p $OUT
BUILD=/tmp/tlemagnan-milccpu-$SLURM_JOB_ID; trap "rm -rf $BUILD" EXIT
# same host snapshot the runner writes
python3 - $OUT <<'EOF'
import json, sys, subprocess
from pathlib import Path
sys.path.insert(0, ".")
import filter_milc_performance_flags as f
arch, feats = f.cpu_info()
model = next(l.partition(":")[2].strip() for l in subprocess.check_output(["lscpu"], text=True).splitlines() if l.lower().startswith("model name"))
Path(sys.argv[1], "host-system-cpu.json").write_text(json.dumps({"CPU Info": {"Architecture": arch, "Model Name": model, "Flags": sorted(feats)},
    "Compilers": {"c": {"clang": "installed"}, "cxx": {"clang++": "installed"}}, "GPU Backends": {}, "Accelerators": {"Accelerators": {}}}, indent=2))
EOF
config() {  # config [<compiler option> <value>]: sweep baseline, optionally one compiler flag changed
python3 - "$@" <<'EOF'
import json, sys, importlib.util
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("r", "milc_bench-random.py"); r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
import filter_milc_performance_flags as f
arch, feats = f.cpu_info()
opts = f.filter_catalog(json.load(open("flags.json")), arch, feats)
c = next(r.sweep_configurations(opts))["config"]
if len(sys.argv) > 2: c["compiler_flags"][sys.argv[1]] = sys.argv[2]
print(json.dumps(c))
EOF
}
for label in base1 base2 O1; do
    case $label in O1) C=$(config -O -O1);; *) C=$(config);; esac
    echo "=== $label $(date)"
    python3 milc_bench-profile.py --build-dir $BUILD --results-dir $OUT --system-info $OUT/host-system-cpu.json \
        --config "$C" --workers 2 --threads 2 --steps 10 --repetitions 5 > $OUT/$label.out 2>&1
    echo "exit $?"; tail -2 $OUT/$label.out
done
echo "=== summary"
for d in $OUT/2026*/; do python3 - $d <<'EOF'
import json, sys
d = sys.argv[1]; b = json.load(open(d + "build.json"))
try:
    m = json.load(open(d + "benchmark.json"))[0]
    print(b["status"], "build", b.get("build_time_seconds"), "s, traj", [round(x, 3) for x in m["samples_trajectory_seconds"]],
          "iters", m["cg_iterations"], "plaq", m["plaquettes"][0], "hash", b["binary"]["code_sha256"][:12])
except OSError:
    print(b.get("status"), b.get("error", "")[:300])
EOF
done
echo "done $(date)"
