#!/bin/bash
#SBATCH --job-name=milc-baseline-eiger
#SBATCH --account=g34
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --output=milc-baseline-eiger-%j.out
#
# MILC CPU baselines on one Eiger node (2x AMD EPYC 7742): baselines/milc_baseline.py inside the MILC CPU image
# (same toolchain, MILC source and 8^4 lattice as the active-sampling sessions of milc_eiger.sbatch).
# Variants: official (documented build, PRECISION=2) and official@single (same with PRECISION=1). No LLM config
# exists for this CPU.
#
# Usage (from a folder that holds a repository copy in ./repo with baselines/ and milc/inputs_bench.template):
#   sbatch milc_eiger_baseline.sbatch
# Results: $BASE/baselines/milc_<variant>_epyc-7742/<UTC time>/ (copy to baselines/results/milc/ in the repo)
#
# Same Container Engine fixes as milc_eiger.sbatch: whole node for the step, SIGCHLD unblocked,
# Ubuntu's library folder first in LD_LIBRARY_PATH.
set -euo pipefail

TAG=${TAG:-no-hardware-random-forest-smac-forest}   # any MILC CPU image: the toolchain is the same in all of them
BASE=${BASE:-$SCRATCH/milc-eiger}
REPO=${REPO:-$BASE/repo}
NAME=${NAME:-epyc-7742}
VARIANTS=${VARIANTS:-official official@single}
IMAGE_NAME="milc-cpu-davide-${TAG}"
SQSH="$BASE/images/${IMAGE_NAME}.sqsh"
RUN="$BASE/baseline-runs/${SLURM_JOB_ID}"
mkdir -p "$BASE/images" "$BASE/baselines" "$RUN"
test -f "$REPO/baselines/milc_baseline.py" && test -f "$REPO/milc/inputs_bench.template"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u +%FT%TZ): variants=$VARIANTS name=$NAME"

CPUS=${SLURM_CPUS_ON_NODE:-$(nproc)}
STEP=(srun -N1 -n1 --cpus-per-task="$CPUS" --cpu-bind=none)
if [[ ! -s "$SQSH" ]]; then
    (cd "$BASE/images" && "${STEP[@]}" enroot import -o "$SQSH.part-$SLURM_JOB_ID" \
        "docker://ghcr.io#jakobklemm/dphpc26:${IMAGE_NAME}")
    mv -f "$SQSH.part-$SLURM_JOB_ID" "$SQSH"
fi

cat > "$RUN/milc.toml" <<EOF
image = "$SQSH"
mounts = ["$REPO:/repo", "$BASE/baselines:/results"]
workdir = "/repo"
writable = true

[env]
PATH = "/opt/venv/bin:/opt/cmake/bin:/usr/lib/llvm-22/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin"
HOME = "/tmp"
CC = ""
CXX = ""
FC = ""
CFLAGS = ""
CXXFLAGS = ""
LDFLAGS = ""
CPATH = ""
LIBRARY_PATH = ""
LD_LIBRARY_PATH = "/usr/lib/x86_64-linux-gnu"
LD_PRELOAD = ""
PKG_CONFIG_PATH = ""
OMP_NUM_THREADS = ""
OMP_PLACES = ""
OMP_PROC_BIND = ""
EOF

UNBLOCK=(python3 -c 'import os, signal, sys; signal.pthread_sigmask(signal.SIG_SETMASK, []); os.execvp(sys.argv[1], sys.argv[1:])')
# shellcheck disable=SC2086
"${STEP[@]}" --environment="$RUN/milc.toml" "${UNBLOCK[@]}" \
    python3 /repo/baselines/milc_baseline.py --name "$NAME" --device cpu --output-root /results $VARIANTS
echo "done at $(date -u +%FT%TZ)"
grep -h '"trajectories_per_s\|"performance' "$BASE"/baselines/milc_*_"$NAME"/*/benchmark.json 2>/dev/null || true
