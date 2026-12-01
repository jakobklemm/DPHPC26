# MILC + QUDA GPU campaigns on the D-INFK student cluster

Build-configuration benchmark of MILC (`su3_rhmd_hisq`, HISQ RHMC) with QUDA on four NVIDIA GPU types.
clang 22.1.8 compiles everything (MILC, QUDA host code and QUDA's CUDA kernels), so the `cuda:` flags reach
the GPU code. Each GPU type is measured from one student account; the toolchain lives in one scratch.

| GPU | arch | node CPU (per job) | catalog | runs | account |
|---|---|---|---|---|---|
| GTX 1080 Ti | sm_61 | 2x Xeon E5-2630 v4 (2 CPUs) | `flags-1080ti-clang.json` | sweep 42 + random 60 | `dphpc_4gpu` |
| RTX 2080 Ti | sm_75 | Xeon Gold 6240 (4 CPUs) | `flags-2080ti-clang.json` | sweep 41 + random 79 | `dphpc` |
| RTX 5060 Ti | sm_120 | Xeon E5-2680 v4 (3 CPUs) | `flags-5060ti-clang.json` | sweep 44 + random 76 | `dphpc` |
| GB10 | sm_121 | 10x Cortex-X925 + 10x A725 (20 CPUs) | `flags-gb10-clang.json` | sweep + random = 120 | `dphpc` |

## Run it (from your own account)

```bash
bash /scratch/users/tlemagnan/milc-campaign/milc/student-cluster/submit_milc.sh <2080ti|5060ti|gb10> [total=120] [jobs=2]
```

This queues `jobs` jobs of 24 h (the cluster maximum; default 2080ti 2, 5060ti 3, gb10 1); each continues where the
previous one stopped. Smoke tests (2026-11-28, one baseline each): 2080 Ti QUDA build 706 s, 12.71 s/trajectory;
5060 Ti 1405 s, 8.75 s; GB10 128 s, 12.72 s (same GPU-code md5 as an earlier GB10 build: builds are reproducible).
Logs: `/scratch/users/$USER/milc-gpu/logs/`, results: `/scratch/users/$USER/milc-gpu/results/<hw>-gpu-{sweep,random,baseline}`
(made readable for others, so the results can be collected without your login). Smoke test (one baseline build +
benchmark): `sbatch -A dphpc --gpus=<hw>:1 -t 1:30:00 campaign_node.sbatch <hw> 120 test`.

Collect: `rsync -a /scratch/users/<user>/milc-gpu/results/ <destination>/`.

## What one configuration does

`milc_gpu_bench-random.py` (sweep = baseline + every option alone; random = team harmonic toggle sampler, seed
20261021, `--min-flags 1`) calls `milc_gpu_bench-profile.py` per configuration:

1. QUDA from scratch (staggered + MILC interface only), `-DCMAKE_CUDA_FLAGS_RELEASE=<cuda flags>`; checks that every
   CUDA compile command carries `--cuda-gpu-arch` and the flags and that the CMake cache has the QUDA options.
   Records the md5 of the GPU code (`.nv_fatbin` of `libquda.so`) as `quda.gpu_code`, then deletes the install
   (~3500 files; scratch has a 512k-file quota).
2. MILC from scratch as in the team's CPU profile (same flag checks and code hash), linked to that QUDA.
3. Benchmark: thermalized 16^4 lattice, 1 trajectory of 10 MD steps; 1 warmup run (fresh QUDA autotuning) + 3 measured
   runs; `benchmark.json` has time per trajectory, CG iterations (from `CONGRAD5`; MILC's `total_iters` is 0 with
   QUDA) and plaquettes.

Baselines are QUDA's own defaults for each architecture (what an nvcc build would get), e.g. FP64 emulation
(`QUDA_FPMP_FLOATFLOAT`) ON on the low-FP64 GPUs sm_75/120/121, dslash double store + BULK prefetch on sm_120/121.

## Toolchain (in /scratch/users/tlemagnan, read-only for others)

- `clang-cuda-test/LLVM-22.1.8-Linux-{X64,ARM64}` (with libomp, lld via clang.cfg), CMake 3.31.6, ninja 1.13.2.
- CUDA 12.8 on x86 nodes (newest with Pascal, runs on driver 580), CUDA 13.1.1 on GB10.
- `milc-campaign/src/milc_qcd` (551dc479), `src/quda` (develop af7e150), `cpm-cache` (Eigen 3.4.0, CCCL v3.6.0-rc0;
  copied to the job's /tmp because CPM writes into it), `data/lattice.l16161616`.
- `env-milc-node.sh` picks the toolchain from `uname -m` and marks the foreign git checkouts as safe.

## Pitfalls found

- **QUDA compares the CUDA *compiler* version with CUDA releases.** With clang that is 22, so `QUDA_VECTORIZE_SINGLE`
  (ON for >= 13.2) and `LDG256` (ON for >= 12.9) switch on although the CUDA toolkit is older. VECTORIZE_SINGLE needs
  `__ffma2_rn` & co. from `crt/sm_100_rt.h`, which clang's CUDA wrapper does not include ("use of undeclared
  identifier '__ffma2_rn'"). Both are pinned to the nvcc defaults in the sm_120/121 catalogs.
- `QUDA_BLAS_PREFETCH_TYPE` is dead in this QUDA (the kernel drivers never call the functors' prefetch; NONE and THREAD
  builds have byte-identical GPU code) -> fixed to THREAD.
- MILC: `GPU_GA=ON` + `GPU_GF=OFF` does not link (`imp_gauge_action_gpu` undefined); `GPU_FF=OFF` aborts in QUDA
  ("t_boundary does not match -1 1"). Blocked by catalog rules (the 1080 Ti sweep ran before and has them as failed).
- GB10: `cuda:-fno-inline-functions` builds take 47 min and the run fails ("Error in unitarization component of the
  hisq fattening: 262144 failures") -> not in the GB10 catalog.
- FP64 emulation ON (GB10 default) changes the physics slightly: plaquette 1.98967 vs 1.99106 with IEEE double
  (1080 Ti and GB10 with emulation OFF agree to 13 digits).
- Same GPU code, separate builds: ~1-2% time difference from QUDA autotuning; repeats of one build: < 0.3%.
- The 1080 Ti sweep entries that change only MILC options reused the baseline's QUDA build (identical GPU code);
  everything after that builds QUDA fresh.
