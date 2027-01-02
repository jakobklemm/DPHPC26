#!/bin/bash
#SBATCH --job-name=milc-as-eiger
#SBATCH --account=g34
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --output=milc-as-eiger-%j.out
#
# One MILC CPU active-sampling session on one Eiger node (2x AMD EPYC 7742, Zen2, 128 cores), with the team's
# published Docker image ghcr.io/jakobklemm/dphpc26:milc-cpu-davide-<TAG>, run through the CSCS Container Engine.
# The session code is the image's own (docker/sample.py); this script only adds the Eiger plumbing.
#
# Usage (run from the folder where the log should go, e.g. $SCRATCH/milc-eiger):
#   sbatch --export=ALL,TAG=no-hardware-random-forest-smac-forest,SEED=0 milc_eiger.sbatch
#   sbatch --export=ALL,TAG=none-gaussian-process,SEED=0 milc_eiger.sbatch
# Smoke test (3 steps, debug partition, max 30 min):
#   sbatch --partition=debug --time=00:30:00 --export=ALL,TAG=none-gaussian-process,SEED=0,STEPS=3 milc_eiger.sbatch
#
# Results: $SCRATCH/milc-eiger/runs/<TAG>-seed<SEED>-<jobid>/data/active-<UTC time>/   (best.json = best build)
#
# Eiger change to the flag space: Zen2 has no AVX-512, so builds with -march=x86-64-v4 would compile and then crash
# (SIGILL) in the benchmark. The job copies the image's sampler and removes that value from space.json when the
# node lacks avx512f (same idea as the sm_75/sm_61 invalid combinations of the CUDA images). The change is written
# to space_override.json, also copied into the session folder.
# Container Engine pitfalls handled below: SIGCHLD arrives blocked inside the container (hangs cmake; step 5
# unblocks it), and host libraries bound into /usr/lib64 shadow Ubuntu's (LD_LIBRARY_PATH in step 2).
set -euo pipefail

TAG=${TAG:-no-hardware-random-forest-smac-forest}
SEED=${SEED:-0}
STEPS=${STEPS:-25}
BASE=${BASE:-$SCRATCH/milc-eiger}
IMAGE_NAME="milc-cpu-davide-${TAG}"
IMAGE_REF="ghcr.io#jakobklemm/dphpc26:${IMAGE_NAME}"
SQSH="$BASE/images/${IMAGE_NAME}.sqsh"
RUN="$BASE/runs/${TAG}-seed${SEED}-${SLURM_JOB_ID}"
mkdir -p "$BASE/images" "$RUN/data"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -u +%FT%TZ): tag=$TAG seed=$SEED steps=$STEPS run=$RUN"

# Steps get the whole node (without -c the step cgroup holds one core).
CPUS=${SLURM_CPUS_ON_NODE:-$(nproc)}
STEP=(srun -N1 -n1 --cpus-per-task="$CPUS" --cpu-bind=none)

# 1. Image -> squashfs, once per tag (imported on the compute node, kept for later jobs)
if [[ ! -s "$SQSH" ]]; then
    echo "importing docker://$IMAGE_REF"
    (cd "$BASE/images" && "${STEP[@]}" enroot import -o "$SQSH.part-$SLURM_JOB_ID" "docker://$IMAGE_REF")
    mv -f "$SQSH.part-$SLURM_JOB_ID" "$SQSH"
fi
ls -l "$SQSH" | tee "$RUN/image.txt"

# 2. Container Engine environment definition. Host variables pass into the container; unset the ones that would
#    change a build or the OpenMP setup (empty string = unset). The image sets PATH etc. itself.
#    LD_LIBRARY_PATH: CE hooks bind host (SLES) Slurm libraries into /usr/lib64 (libcurl, libyaml, ...) and put
#    /lib64:/usr/lib64 first in the loader path; llvm-objdump (code hash) then loads the host libcurl and dies
#    with "libldap_r-2.4.so.2: cannot open shared object file". Ubuntu's own folder first = same libraries as docker.
cat > "$RUN/milc.toml" <<EOF
image = "$SQSH"
mounts = ["$RUN:/out"]
workdir = "/workspace"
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
CE=("${STEP[@]}" --environment="$RUN/milc.toml")

# 3. What the container sees (CPU count, AVX-512, leaked variables)
"${CE[@]}" bash -c 'echo "nproc=$(nproc)"; lscpu | grep -E "^(Model name|Socket|Core|Thread)"; \
    echo "avx512f_cpus=$(grep -c avx512f /proc/cpuinfo || true)"; grep SigBlk /proc/self/status; \
    env | grep -E "^(PATH|CC|CXX|CFLAGS|CXXFLAGS|LDFLAGS|LD_LIBRARY_PATH|OMP_[A-Z_]*|SAMPLER_DIR|ACTIVE_SAMPLING_[A-Z]*|MILC_[A-Z]*|OUTPUT_DIR)=" | sort' \
    | tee "$RUN/container-env.txt"

# 4. Sampler copy with the Eiger flag-space change
cat > "$RUN/prepare_sampler.py" <<'EOF'
import json
import shutil
from pathlib import Path

src, dst = Path("/opt/sampler"), Path("/out/sampler")
shutil.copytree(src, dst, dirs_exist_ok=True)
flags = set()
for line in Path("/proc/cpuinfo").read_text().splitlines():
    if line.startswith("flags"):
        flags = set(line.split(":", 1)[1].split())
        break
space = json.loads((dst / "space.json").read_text())
removed = {}
if "avx512f" not in flags:
    for option, values in space.items():
        bad = [v for v in values if isinstance(v, str) and "x86-64-v4" in v]
        if bad:
            space[option] = [v for v in values if v not in bad]
            removed[option] = bad
            if not space[option]:
                raise SystemExit(f"removing {bad} leaves no value for {option}")
(dst / "space.json").write_text(json.dumps(space, indent=2, sort_keys=True) + "\n")
note = {"reason": "Eiger node (AMD EPYC 7742, Zen2) has no AVX-512 (no avx512f in /proc/cpuinfo); "
                  "-march=x86-64-v4 builds would crash with SIGILL",
        "host_has_avx512f": "avx512f" in flags, "removed": removed,
        "space_sizes": {k: len(v) for k, v in space.items()}}
(dst / "space_override.json").write_text(json.dumps(note, indent=2) + "\n")
print(json.dumps(note, indent=2))
EOF
"${CE[@]}" python3 /out/prepare_sampler.py

# 5. The session. Processes the Container Engine starts have SIGCHLD blocked (inherited from slurmstepd); cmake
#    then never notices that its children exited and hangs at the first configure. Clear the signal mask, then exec
#    (exec keeps the cleared mask).
UNBLOCK=(python3 -c 'import os, signal, sys; signal.pthread_sigmask(signal.SIG_SETMASK, []); os.execvp(sys.argv[1], sys.argv[1:])')
"${CE[@]}" "${UNBLOCK[@]}" env SAMPLER_DIR=/out/sampler /usr/local/bin/sample --steps "$STEPS" --seed "$SEED" --output /out/data
for session in "$RUN"/data/active-*/; do
    cp "$RUN/sampler/space_override.json" "$RUN/image.txt" "$RUN/container-env.txt" "$session"
done
echo "done at $(date -u +%FT%TZ)"
cat "$RUN"/data/active-*/best.json 2>/dev/null || true
