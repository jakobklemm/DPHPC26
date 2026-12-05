# MILC CPU-only runs on Apple M1 Max (ARM)

Theotime, 2026-12-04/05. 565 campaign runs + 4 runs of MILC's default build, 0 failed.

## Hardware and software

- MacBook Pro, Apple M1 Max: arm64, 8 performance + 2 efficiency cores, 32 GB. On the charger, Low Power
  Mode off, Mac idle (runs stop by themselves when the charger is unplugged).
- macOS 27.2, Apple clang 21.0.0, Homebrew libomp 22.1.3 for OpenMP.
- MILC `551dc479` (same as the other campaigns), lattice `lattice.l8888` (md5 `5d17ddbf...`, the same file as
  the 1080 Ti CPU runs), `su3_rhmd_hisq`, 10 MD steps, 5 repetitions.
- Threads: 8 when `OMP=ON`, 1 when `OMP=OFF`.

## Folders

| Folder | What | Runs |
|---|---|---|
| `m1max-cpu-baseline` | MILC's own default build (below), not the campaign harness | 4 |
| `m1max-cpu-sweep` | team runner, `sweep` mode; entry 1 = every option at its first catalog value | 61 |
| `m1max-cpu-random-harmonic-500` | team runner, `random --count 500` (seed 20261021, unique configurations) | 500 |

## `m1max-cpu-baseline`: the creators' default build

This is the build a user gets by following MILC itself, without choosing anything: a fresh copy of the
sources, then `cd ks_imp_rhmc && cp ../Makefile . && make su3_rhmd_hisq` with every Makefile variable at
its default:

- `COMPILER ?= gnu`, so `MY_CC ?= gcc`, which is Apple clang 21 on macOS (the same compiler as the campaign)
- `OPT ?= -O3 -g`, no `-mcpu`/`-march` (`ARCH` empty)
- `MPP ?= false`, `PRECISION ?= 2`, OpenMP off, `KS_MULTICG=HYBRID`, `-DC_GLOBAL_INLINE`
- plain serial `make`, as documented

The benchmark is the same as in the campaign: same input template and lattice, 10 MD steps, 5 repetitions,
parsed by `milc_bench-profile.py`. `build.json` has `build_system`, `documented_default` and
`sample_compile_command`. For the data loader, `cmake` holds the same MILC options in campaign terms
(`OMP=OFF`, the other options at their first value) and `compiler_flags` is `["-O3", "-g"]`.

| Build | Time per trajectory | Build |
|---|---|---|
| Creators' default (this folder, mean of 4) | 10.69 s | 14.6 s, serial `make` |
| Campaign start configuration (sweep entry 1, `OMP=ON`, 8 threads) | 19.05 s | 4.4 s, 10 workers |
| Sweep entry `OMP=OFF` (closest campaign build) | 10.66 s | |

- Same physics: CG iterations 1565 and the same plaquette as the campaign builds.
- The machine code differs from every campaign build (code hash `556b637116c6...`). The Makefile adds other
  defines and `-std=c99`, so this is not the same binary as any configuration of the CMake harness.
- On this machine the default build is about 1.8x faster than the campaign's start configuration, because
  OpenMP with 8 threads is slower than 1 thread on the 8^4 lattice.

Until 2026-12-05 this folder held 4 runs of the campaign's start configuration (2 before the sweep, 2 after
the random runs, 19.1 / 18.8 s, drift check). They were replaced by the default build; sweep entry 1 has
the same configuration.
