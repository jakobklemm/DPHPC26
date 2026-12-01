# GROMACS clang-CUDA GPU campaign on the D-INFK student cluster (RTX 2080 Ti)

Build-configuration benchmark of GROMACS 2026.4 (`gmx mdrun`, GPU-resident) on an RTX 2080 Ti (sm_75). clang 22.1.8
compiles everything (CPU code and the CUDA kernels), so the `cuda:` flags reach the GPU code. Same benchmark,
toolchain and runner as the 5060 Ti and GB10 clang runs (`gromacs/results/5060ti-clang-*`, `gb10-clang-*`); only
the GPU differs. Run from one student account; the toolchain and sources live in tlemagnan's scratch (read-only).

| GPU | arch | node CPU (per job) | catalog | runs | account |
|---|---|---|---|---|---|
| RTX 2080 Ti | sm_75 | Xeon Gold 6240 (4 CPUs) | `flags-2080ti-clang.json` | sweep 34 + random 80 + baseline 2 | `dphpc` |

The catalog is `flags-5060ti-clang.json` with `CMAKE_CUDA_ARCHITECTURES=75` (same options and values). The plan
is filtered for the node CPU (e.g. `GMX_SIMD=AVX_512` only where the CPU has it), so it can differ slightly from
the 5060 Ti plan.

## Run it (from your own account)

```bash
bash /scratch/users/tlemagnan/gromacs-shared/student-cluster/submit_gromacs.sh 2080ti [random=80] [jobs=2]
```

Queues `jobs` jobs of 24 h (cluster maximum); each continues where the previous one stopped (a second job only
runs what is left, usually a few hours). Status: `bash .../status_gromacs.sh`. Logs:
`/scratch/users/$USER/gromacs-gpu/logs/`, results: `/scratch/users/$USER/gromacs-gpu/results/2080ti-clang-{sweep,random80,baseline}`
(made readable for others, so they can be collected without your login).
Smoke test (one baseline build + benchmark): `sbatch -A dphpc --gpus=2080ti:1 -t 1:00:00 campaign_gromacs_node.sbatch 2080ti 80 test`.
Smoke test 2026-12-01 (job 7000, studgpu-node13): baseline build 380 s, `GMX_SIMD=AVX_512` (auto-detected),
206.6 ns/day (runs 215.8 / 204.7 / 199.2), 9 min in total -> ~9-10 min per configuration, campaign ~20 h.

## What one configuration does

`gromacs_gpu_bench-random.py` (sweep = baseline + every option alone; random = team harmonic toggle sampler,
seed 20261021, `--min-flags 1`) calls `gromacs_gpu_bench-profile.py` per configuration:

1. GROMACS + FFTW 3.3.10 from scratch in the job's `/tmp`, clang as C/C++ and CUDA compiler (CCCL 3.4.3 headers,
   because CUDA 12.8's cub does not compile with clang 22), the catalog flags on every compile; checked against the
   requested flags (`build.json`).
2. `gmx mdrun` on `water_0096.tpr`, 50000 steps, everything on the GPU (nonbonded, PME, bonded, update),
   `-resethway`; 1 warmup + 3 measured runs; `benchmark.json` has ns/day per run.

Baseline = first catalog value of each option = a default Release build (`-O3`, `-march=x86-64`, GROMACS's SIMD
for this CPU, CUDA `-O3 -ffp-contract=fast`).

## Toolchain (in /scratch/users/tlemagnan, read-only for others)

- `clang-cuda-test/LLVM-22.1.8-Linux-X64` (libomp, lld), `clang-cuda-test/cccl-3.4.3`, CMake 3.31.6
  (`clang-campaign/bin-x86`), CUDA 12.8 module.
- `gromacs-campaign/gromacs/{gromacs-src (2026.4), fftw-3.3.10.tar.gz, inputs/water_0096.tpr}`.
- `gromacs-shared/gromacs/` = this repo's runner scripts (`origin/master`) + catalog; `gromacs-shared/student-cluster/`.
