# Active sampling results

For each application always separate results in 
- Clean: Actually usable results that were recorded in a real deployment on new, never before seen hardware
- Contaminated: The training data contained this hardware already, results only for testing, not meaningful for evaluation

## GROMACS on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Six sessions in `gromacs/clean/`, run with the `docker/gromacs.cpu.Dockerfile` image
(`EXCLUDE=i5-1038ng7`, no runs from this CPU in the training data), 25 steps, 2 initial,
CPU workload `water_0048.tpr`, 2000 steps, 1 warmup + 3 measured runs, metric ns/day,
8 threads. Baseline: `baselines/results/gromacs_official_i5-1038ng7_clang/` (official
clang build, same workload, **9.41 ns/day**). Scripts and patches used:
`gromacs/i5-1038ng7-setup/`.

| Pretrained | Local model | Seed | Session | Best (ns/day) | vs. baseline | Failed builds |
|---|---|---|---|---|---|---|
| no-hardware-random-forest | smac-forest | 0 | active-20261211T231115180181Z | 14.10 | +50% | 1 |
| no-hardware-random-forest | smac-forest | 1 | active-20261212T053729466259Z | 15.69 | +67% | 2 |
| no-hardware-random-forest | smac-forest | 42 | active-20261212T120859553728Z | 13.86 | +47% | 2 |
| none | gaussian-process | 0 | active-20261212T184052014552Z | 15.47 | +64% | 0 |
| none | gaussian-process | 1 | active-20261213T010617427643Z | 3.05 | -68% | 0 |
| none | gaussian-process | 42 | active-20261213T090728484622Z | 13.81 | +47% | 0 |

With pretraining every seed beats the baseline by 47-67%. Without pretraining the result
depends on the two random starting builds: in seed 1 both were slow (SSE4.1 without SIMD
kernels, and no SIMD at all, 2.8 ns/day) and the gaussian process kept sampling near them
for all 23 model steps without trying AVX2/AVX-512 SIMD kernels.

Limitation: inlining forced. The search space was restricted with
`gromacs/i5-1038ng7-setup/gromacs-active-sampling-space.json` (copied to
`gromacs/active-sampling-space.json` before `sample prepare`), which removes
`-fno-inline-functions`, the same mechanism the MILC space uses for
`cuda:-fno-inline-functions`. In the campaign data `-fno-inline-functions` is 10-25x slower
on every CPU, and on this laptop one such step (with full LTO, static) took 4-5 hours to
build and benchmark. A first gaussian-process seed 0 session with the full space was stopped
after 3 steps (0.27-0.46 ns/day, about 10 hours) and is not included. All 150 builds above
use `-finline-functions`.

Workarounds for Docker Desktop on this CPU (both only change how the binary starts, not the
simulation): the Docker VM hides the `rdtscp` instruction, so GROMACS was built with
`GMX_USE_RDTSCP=OFF` (`live_gromacs-rdtscp-off.patch`, also used by the baseline), and the
AVX-512 FMA unit probe in `src/gromacs/hardware/identifyavx512fmaunits.cpp`, which runs at
every mdrun start and hard-codes `rdtscp`, was patched to `lfence; rdtsc`
(`identifyavx512fmaunits-rdtscp.patch`). Without these, every binary dies with SIGILL.

Measurement conditions: Docker VM with 6 GB RAM and 8 CPUs, 60 W charger. All 5 failed
builds are `-flto=full` links killed for lack of memory in the 6 GB VM; they are recorded
as failed builds. Under full load the CPU speed limit dipped briefly to 78-97% several
times (thermal); in 8 of 145 benchmarked steps the three measured runs differ by more than
10%. Five of six sessions started after the 20-minute wait for a quiet machine with
60-155% background CPU (mostly the Docker VM itself and Spotlight indexing).
