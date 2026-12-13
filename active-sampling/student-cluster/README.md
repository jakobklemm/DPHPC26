# Active Sampling on the ETH Student Cluster (`llama.cpp`, MILC and GROMACS, CUDA)

This folder runs CUDA active sampling via Slurm batch jobs on the D-INFK Student Cluster (`ssh cluster`):
`llama.cpp` (default), MILC + QUDA (`--app milc`, see [MILC](#milc--quda---app-milc) below) and GROMACS
(`--app gromacs`, see [GROMACS](#gromacs---app-gromacs) below).
The job calls the same entry point as the Docker images (`docker/sample.py`), so a cluster session and a
container session run identical code.

The workflow has two commands:
1. **One-time setup** (`setup_cluster.sh` on the headnode, 0 GPU hours): creates `venv-x86_64` and `venv-aarch64`, and trains the pretrained models on `llama/results/` for each target GPU and architecture into `/scratch/users/$USER/active-sampling/weights/<device>/<pretrained>/pretrained-<pretrained>.joblib`.
2. **Submit** (`submit.sh`): submits the Slurm job with explicit `--device`, `--pretrained`, and `--model` (no defaults), using the trained weights on `/scratch` and the shared GGUF model at `/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf`.

Clang 22.1.8, CMake 3.31.6, and Ninja 1.13.2 are reused from `/scratch/users/tlemagnan/`, paired with the cluster `cuda/12.8` (`x86_64`) or `cuda/13.1` (`aarch64`/GB10) modules. Slurm jobs install **no external dependencies** at runtime.

## Supported CUDA Devices

| `--device` | GPU | Arch | CUDA module | CPUs / GPU | Excluded from pretraining |
|---|---|---|---|---|---|
| `1080ti` | GTX 1080 Ti (`sm_61`) | `x86_64` | `cuda/12.8` | 2 | `1080ti` |
| `2080ti` | RTX 2080 Ti (`sm_75`) | `x86_64` | `cuda/12.8` | 4 | `2080ti` |
| `5060ti` | RTX 5060 Ti (`sm_120`) | `x86_64` | `cuda/12.8` | 3 | `5060ti` |
| `gb10` | NVIDIA GB10 (`sm_121`) | `aarch64` | `cuda/13.1` | 20 | `gb10` |

## 1. One-Time Setup (Headnode, 0 GPU Hours)

Clone this repository onto `/scratch/users/$USER/dphpc26` on the cluster and run `setup_cluster.sh`:

```bash
ssh cluster
cd /scratch/users/$USER
git clone <your-repo-url> dphpc26
cd dphpc26

./active-sampling/student-cluster/setup_cluster.sh --pretrained hardware
```

`setup_cluster.sh` prepares:
- `/scratch/users/$USER/active-sampling/venv-x86_64` and `/scratch/users/$USER/active-sampling/venv-aarch64` (with matching pinned package versions)
- `/scratch/users/$USER/active-sampling/weights/<device>/<pretrained>/` (`config.json`, `space.json`, `pretrained-<pretrained>.joblib`)

Slurm jobs reference the shared GGUF at `/scratch/users/jklemm/qwen2.5-3b-instruct-q4_k_m.gguf` directly.

Pass `--with-catboost` if you plan to run `catboost` or `no-hardware-catboost`.

## 2. Submit a Slurm Job

All three arguments (`--device`, `--pretrained`, `--model`) are required with no defaults:

```bash
# Submit a 25-step job:
./active-sampling/student-cluster/submit.sh \
  --device 5060ti \
  --pretrained hardware \
  --model sparse-bayes

# Preview the sbatch command without submitting:
./active-sampling/student-cluster/submit.sh \
  --device 5060ti \
  --pretrained hardware \
  --model sparse-bayes \
  --dry-run
```

Monitor and inspect outputs:
- Queue status: `squeue -u $USER`
- Live log: `tail -f /scratch/users/$USER/active-sampling/logs/active-sampling-<jobid>.out`
- Results: `/scratch/users/$USER/active-sampling/results/<device>/<pretrained>__<model>/active-*/` (plus `gp-warnings-<jobid>.log`)

## Notes & Pitfalls

- **Shared-node thread count (`LLAMA_THREADS`)**: Shared GPU nodes (`1080ti`, `2080ti`, `5060ti`) allocate 2–4 CPU cores out of 20–36 on the host. `active_sampling.sbatch` exports `LLAMA_THREADS=$(nproc)` so `ml/live_llama.py` passes `-t $(nproc)` to `llama-bench` and avoids `GGML_OPENMP=OFF` busy-wait contention.
- **GB10 memory cache**: On `gb10`, `active_sampling.sbatch` runs `/usr/bin/drop-caches` before building/benchmarking so buffer cache does not restrict unified VRAM.
- **Account override**: Use `--account dphpc_4gpu` (for `submit.sh`) or `ACCOUNT=dphpc_4gpu` if needed (e.g. when using the `dphpc_4gpu` allocation).

## MILC + QUDA (`--app milc`)

Same two steps with `--app milc`. Everything MILC-specific lives under `/scratch/users/$USER/active-sampling/milc/`.

```bash
# 1. One-time setup on the headnode (0 GPU hours): venvs (shared with llama) + weights per device and pretrained model
./active-sampling/student-cluster/setup_cluster.sh --app milc --pretrained none
./active-sampling/student-cluster/setup_cluster.sh --app milc --pretrained no-hardware-random-forest

# 2. Submit one 25-step session (one job = one session; repeat with another --seed)
./active-sampling/student-cluster/submit.sh --app milc --device 2080ti \
  --pretrained no-hardware-random-forest --model smac-forest --seed 0
./active-sampling/student-cluster/submit.sh --app milc --device gb10 \
  --pretrained none --model gaussian-process --seed 1
```

**What one step does** (`ml/live_milc.py`, the same harness and benchmark as the MILC GPU campaigns in `milc/results/`):
builds QUDA from source with the proposed QUDA options and GPU flags (clang 22 compiles its CUDA code, so the flags
reach the GPU kernels), builds MILC `su3_rhmd_hisq` against it with the proposed CMake options and CPU flags, checks
that every flag reached the compile commands, then runs 1 warmup (QUDA autotuning) + 3 measured trajectories of 10 MD
steps on the 16^4 lattice. Performance = trajectories per second (mean of the 3). A build that fails is recorded and
never proposed again. Each session also re-measures the model's current best prediction after every step
(`<step>-prediction/`, reused when that build was already measured).

**Inputs** (read-only, shared from `/scratch/users/tlemagnan/milc-campaign`, override with `MILC_SHARED=<dir>`;
jobs need no network):

| What | Path | Version |
|---|---|---|
| MILC source (git checkout) | `src/milc_qcd` | `551dc479` |
| QUDA source (git checkout) | `src/quda` | `af7e1508` (develop) |
| Thermalized 16^4 lattice | `data/lattice.l16161616` | sha256 `5a262b00…`, same file as `milc/data/` and all GPU campaign runs |
| QUDA's CMake downloads (CPM.cmake, Eigen, CCCL) | `cpm-cache` | copied into the job (CPM needs a writable cache) |
| Toolchain | as llama: clang 22.1.8, CMake 3.31.6, Ninja; `cuda/12.8` (x86) or `cuda/13.1` (GB10) | |

**Outputs:** `/scratch/users/$USER/active-sampling/milc/results/<device>/<pretrained>__<model>/active-<UTC time>/`
with `session.json` (settings, flag space), one folder per step (`0001/`, `0002/`, …; loadable runs: `build.json`,
`benchmark.json`, `system.json`, `source.yml`, logs, QUDA `tunecache.tsv`), `evaluation/` tables and `best.json`.
Log: `/scratch/users/$USER/active-sampling/logs/active-sampling-milc-<jobid>.out`.

**Flag space:** the values measured in `milc/results/` (without the target device), minus the session rules in
`milc/active-sampling-space.json`: no GPU code without inlining (`cuda:-fno-inline-functions`: 135 min QUDA build on a
2080 Ti, fails at run time on GB10) and `QUDA_VECTORIZE_SINGLE=OFF` (its default turns ON with clang on sm_100+ and
does not compile). `GPU_GF=OFF` / `GPU_FF=OFF` never appear (no such run succeeded: QUDA aborts).

**Threads:** OpenMP threads = physical cores of the job, compile jobs = all its CPUs (`docker/sample.py`; override
with `MILC_THREADS` / `MILC_WORKERS`): 4 on a 2080 Ti job, 10 on GB10 — the same counts as the training data.

**Cost** (measured in the campaigns; a 25-step session is about 30–45 builds incl. prediction checks):

| `--device` | per build + benchmark | 25-step session | default `--time` |
|---|---|---|---|
| `gb10` | ~5 min (QUDA ~2.5 min on 20 CPUs) | ~3–4 GPU-h | 10 h |
| `2080ti` | ~15 min (QUDA ~12 min on 4 CPUs) | ~8–11 GPU-h | 24 h |
| `5060ti` | ~26 min (QUDA ~23 min on 3 CPUs) | ~13–20 GPU-h | 24 h |
| `1080ti` | ~32 min (QUDA ~30 min on 2 CPUs) | ~16–24 GPU-h | 24 h (may not finish) |

A session is not resumable: a job that hits its time limit keeps the finished steps, but the session ends there.

**Many sessions:** the `dphpc` QOS runs 1 job per user and accepts at most 3 submitted jobs, so a list of sessions
is fed by `queue_sessions.sh` on the login node (works for llama too; restart it after the Sunday-midnight reboot):

```bash
cat > ~/milc-queue.txt <<'EOF'
# app device pretrained model seed
milc 2080ti no-hardware-random-forest smac-forest 0
milc gb10 none gaussian-process 1
EOF
nohup setsid ./active-sampling/student-cluster/queue_sessions.sh ~/milc-queue.txt > ~/milc-queue.log 2>&1 < /dev/null &
```

Submitted lines move to `~/milc-queue.txt.submitted` (with job ids). The runner stops if a session fails within
15 minutes. `python3 active-sampling/student-cluster/session_rows.py <results dir>` prints one tab-separated row
per finished session for the Active Sampling Runs sheet.


## GROMACS (`--app gromacs`)

Same two steps with `--app gromacs`. Everything GROMACS-specific lives under `/scratch/users/$USER/active-sampling/gromacs/`;
the venvs are shared with llama and MILC.

```bash
# 1. One-time setup on the headnode (0 GPU hours): weights per device and pretrained model
./active-sampling/student-cluster/setup_cluster.sh --app gromacs --pretrained none
./active-sampling/student-cluster/setup_cluster.sh --app gromacs --pretrained no-hardware-random-forest

# 2. Submit one 25-step session (one job = one session; repeat with another --seed)
./active-sampling/student-cluster/submit.sh --app gromacs --device 2080ti \
  --pretrained no-hardware-random-forest --model smac-forest --seed 0
```

**What one step does** (`ml/live_gromacs.py`, the same configure, mdrun command and `benchmark.json` as the GROMACS
clang GPU campaigns in `gromacs/results/*-clang-*`): builds GROMACS 2026.4 from source with the proposed CMake options,
CPU flags and GPU flags (clang 22 compiles the CUDA code, so the flags reach the GPU kernels), checks with
`gmx --version` that it built the requested SIMD level, precision and GPU support, then runs 1 warmup + 3 measured
mdruns of `water_0096.tpr` (96k atoms, 50000 steps, GPU-resident: `-nb gpu -pme gpu -bonded cpu -update gpu`,
`-resethway -notunepme`). Performance = ns/day (mean of the 3).

**Inputs** (read-only, shared from `/scratch/users/tlemagnan/gromacs-campaign/gromacs`, override with
`GROMACS_SHARED=<dir>`; jobs need no network):

| What | Path | Version |
|---|---|---|
| GROMACS source (release tarball) | `gromacs-src` | 2026.4 |
| FFTW tarball (GROMACS builds it for `GMX_FFT_LIBRARY=fftw3`) | `fftw-3.3.10.tar.gz` | md5 `8ccbf6a5…` |
| Benchmark input | `inputs/water_0096.tpr` | sha256 `ffaeb36a…` (checked by the job), same file as all GPU campaign runs |
| CCCL headers (CUDA's own cub does not compile with clang 22) | `/scratch/users/tlemagnan/clang-cuda-test/cccl-3.4.3` (override with `GROMACS_CCCL`) | 3.4.3 |
| Toolchain | as llama: clang 22.1.8, CMake 3.31.6; `cuda/12.8` (x86) or `cuda/13.1` (GB10) | |

**Outputs:** `/scratch/users/$USER/active-sampling/gromacs/results/<device>/<pretrained>__<model>/active-<UTC time>/`,
same layout as MILC. Log: `/scratch/users/$USER/active-sampling/logs/active-sampling-gromacs-<jobid>.out`.

**Threads:** mdrun OpenMP threads = physical cores of the job, compile jobs = all its CPUs (`docker/sample.py`;
override with `GROMACS_THREADS` / `GROMACS_WORKERS`): 4 on a 2080 Ti job, 3 on a 5060 Ti job. On GB10 the job uses
all 20 CPUs for mdrun, as the GB10 campaign did (the physical-core rule would give 10 there). Same counts as the
training data.

**Cost** (median per build + benchmark in the clang campaigns; a 25-step session is about 30–45 builds incl.
prediction checks): `gb10` ~4 min (default `--time` 10 h), `2080ti` ~9 min, `5060ti` ~14 min (24 h). Builds with
`-flto=full` take 30–60 min on GB10; they caused every build over 30 min there.

`queue_sessions.sh` and `session_rows.py` work for GROMACS too (queue line: `gromacs 2080ti none gaussian-process 0`).
