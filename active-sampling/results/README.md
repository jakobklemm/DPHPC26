# Active sampling results

For each application always separate results in 
- Clean: Actually usable results that were recorded in a real deployment on new, never before seen hardware
- Contaminated: The training data contained this hardware already, results only for testing, not meaningful for evaluation

## llama.cpp on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Six sessions in `llama/clean/`, run with the `docker/llama.cpp.cpu.Dockerfile` image
(`EXCLUDE=i5-1038ng7`, so no runs from this CPU were in the training data), 25 steps,
2 initial, workload pp512 + tg128, Qwen2.5-3B Q4_K_M. Baseline:
`baselines/results/llama/llama_official_i5-1038ng7.json` (pp512 51.02, tg128 10.07 tok/s).
LLM baseline (GPT-6.2 Medium, `llm_baseline/GPT_6.2_Medium/llama/intel-i5-1038ng7.json`):
`baselines/results/llama/llama_gpt62_i5-1038ng7.json` (pp512 95.06, tg128 15.23 tok/s), measured 2026-12-14 with
`baselines/llama_local.py --custom` in the same image, model and llama.cpp commit (922f53e) as the official
baseline. The config as given does not build here: `GGML_LTO=ON` makes `libggml.a` LLVM bitcode, but `llama-bench`
is linked without `-flto`, so clang calls GNU ld without the LLVM plugin and the link fails ("file format not
recognized", log in `llama/i5-1038ng7-llm-baseline/`). The measured build is
`baselines/llm_fixed/GPT_6.2_Medium-fixed/llama/intel-i5-1038ng7.json`: the same config plus
`CMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld` (a linker that reads bitcode; LTO stays on, nothing else changed), as for the
GB10 MILC config. It ran on a quiet machine (20% background CPU, no swapping), unlike the official baseline and the
sessions (see the conditions below), so it is not directly comparable with them.

| Pretrained | Local model | Seed | Session | Best (tok/s) |
|---|---|---|---|---|
| none | gaussian-process | 0 | active-20261209T172205735321Z | 25.34 |
| none | gaussian-process | 1 | active-20261209T212631265099Z | 32.25 |
| none | gaussian-process | 42 | active-20261210T015756788273Z | 12.87 |
| no-hardware-random-forest | smac-forest | 0 | active-20261210T062559391851Z | 31.28 |
| no-hardware-random-forest | smac-forest | 1 | active-20261210T102529396584Z | 29.33 |
| no-hardware-random-forest | smac-forest | 42 | active-20261210T140853935141Z | 31.49 |

Measurement conditions (read before comparing): Docker Desktop on macOS, VM with 8 GB of
the 16 GB RAM, so the host was swapping during most sessions, and macOS background services
(iCloud Mail sync, photo analysis) caused bursts of CPU load. tg128 is the most affected:
on a quiet machine it is about 10-11 tok/s, under this load it often dropped to 2-3 tok/s.
gaussian-process seed 42 and the first 18 steps of seed 0 were hit hardest. The CPU was
never thermally throttled (61 W charger, speed limit 100%). In gaussian-process seed 1,
step 2 (`-Os -march=x86-64-v2`) ran out of memory while compiling `repack.cpp` and is
recorded as a failed build.

## MILC (`su3_rhmd_hisq` + QUDA) on RTX 2080 Ti and GB10 (student cluster)

Twelve sessions in `milc/clean/`, run with `active-sampling/student-cluster/` (`--app milc`), 25 steps, 2 initial,
workload `cuda:16^4:10` (16^4 lattice, 1 trajectory of 10 MD steps, 1 warmup + 3 measured runs), metric
trajectories/s (higher is better). Each session excluded its own GPU from the training data (`exclude` in
`session.json`). GPU code is compiled by clang 22.1.8 in every build (`cuda_compiler` in each step's `build.json`);
nvcc was not used. 0 failed builds in all sessions.

| GPU | Pretrained | Local model | Seed | Session | Best (traj/s) |
|---|---|---|---|---|---|
| 2080 Ti | no-hardware-random-forest | smac-forest | 0 | active-20261208T145058769518Z | 0.2533 |
| 2080 Ti | no-hardware-random-forest | smac-forest | 1 | active-20261209T115646925575Z | 0.2493 |
| 2080 Ti | no-hardware-random-forest | smac-forest | 42 | active-20261210T090040192076Z | 0.2546 |
| 2080 Ti | none | gaussian-process | 0 | active-20261208T212443654278Z | 0.1188 |
| 2080 Ti | none | gaussian-process | 1 | active-20261209T221632274887Z | 0.0861 |
| 2080 Ti | none | gaussian-process | 42 | active-20261210T184130130471Z | 0.0444 |
| GB10 | no-hardware-random-forest | smac-forest | 0 | active-20261209T091451209638Z | 0.1926 |
| GB10 | no-hardware-random-forest | smac-forest | 1 | active-20261209T192652103211Z | 0.1920 |
| GB10 | no-hardware-random-forest | smac-forest | 42 | active-20261211T005957871608Z | 0.1824 |
| GB10 | none | gaussian-process | 0 | active-20261209T064246327423Z | 0.1063 |
| GB10 | none | gaussian-process | 1 | active-20261210T160921695013Z | 0.1768 |
| GB10 | none | gaussian-process | 42 | active-20261211T041133434672Z | 0.1256 |

The other sessions in `milc/clean/` are on the GTX 1660 Ti (Docker image, `session.json` has the settings).

Baselines (`baselines/milc_baseline.py`, results in `baselines/results/milc/`, same benchmark, QUDA built with
clang as CUDA compiler). The best sessions all use `PRECISION=1`, so compare them with the `@single` rows:

| GPU | official (double) | official @single | GPT-6.2 LLM (double) | GPT-6.2 LLM @single |
|---|---|---|---|---|
| 2080 Ti | 0.0788 | 0.2304 | 0.0784 | 0.2298 |
| GB10 | 0.0805 | 0.1772 | 0.0809 (fixed) | 0.1766 (fixed) |

GB10 LLM: the GPT-6.2 config as given does not build (`ARCH=arm64` makes MILC's library Makefiles pass the
Apple-only `-arch arm64` to gcc; failed build kept in `milc_gpt-6-2-medium_gb10/`). The "fixed" rows use
`baselines/llm_fixed/GPT_6.2_Medium-fixed/milc/nvidia-gb10.json` (`ARCH` removed, nothing else changed).

Only baseline runs made with `milc_baseline.py` from f238a0049 on are valid for `COMPILER=gnu` + `OMP=true` builds
(all official variants, LLM on 2080 Ti): before that fix, gcc's OpenMP library was linked next to clang's and pinned
all OpenMP threads to one core. The cluster results here are the reruns with the fix.

## MILC (`su3_rhmd_hisq` + QUDA) on GH200 (CSCS Daint)

Six sessions in `milc/clean/`, run natively on one Daint node (4x GH200: Neoverse-V2 72-core CPU + H100, sm_90)
with `docker/sample.py` (`ACTIVE_SAMPLING_APP=milc`, `ACTIVE_SAMPLING_DEVICE=cuda`) inside the
`prgenv-gnu/26.9:v3` uenv (CUDA 13.4), one session per GH200 superchip, 25 steps, 2 initial, workload
`cuda:16^4:10`, metric trajectories/s (higher is better). Pretrained weights from
`active-sampling/student-cluster/train_local.py --app milc --exclude gh200 --arch arm64` (the MILC training data has
no GH200 runs). GPU code is compiled by clang 22.1.8 in every build (`cuda_compiler` in each step's `build.json`).
`platform` in `session.json` is `Neoverse-V2 + CUDA device`. 0 failed builds in all sessions.

| GPU | Pretrained | Local model | Seed | Session | Best (traj/s) | Best `PRECISION` |
|---|---|---|---|---|---|---|
| GH200 | no-hardware-random-forest | smac-forest | 0 | active-20261217T053759861234Z | 0.8296 | 1 |
| GH200 | no-hardware-random-forest | smac-forest | 1 | active-20261217T053759861235Z | 0.8337 | 1 |
| GH200 | no-hardware-random-forest | smac-forest | 42 | active-20261217T053759861252Z | 0.8982 | 1 |
| GH200 | none | gaussian-process | 0 | active-20261217T054359279107Z | 0.3174 | 2 |
| GH200 | none | gaussian-process | 1 | active-20261217T054359279096Z | 0.2295 | 2 |
| GH200 | none | gaussian-process | 42 | active-20261217T054359279086Z | 0.5025 | 2 |

Baselines on GH200 are in `baselines/results/milc/` (`*_gh200`).

## llama.cpp on GH200 (CSCS Daint)

Six sessions in `llama/clean/`, run natively on one Daint node (4x GH200: Neoverse-V2 72-core CPU + H100, sm_90)
with `docker/sample.py` (`ACTIVE_SAMPLING_APP=llama.cpp`, `ACTIVE_SAMPLING_DEVICE=cuda`) inside the
`prgenv-gnu/26.3:v1` uenv (CUDA 13.1: clang 22 cannot link the device code of CUDA 13.4), one session per GH200
superchip, 25 steps, 2 initial, workload pp512 + tg128, Qwen2.5-3B Q4_K_M, llama.cpp 922f53e with
`llama/clang-cuda.patch`, `LLAMA_THREADS=72`. Pretrained weights from
`active-sampling/student-cluster/train_local.py --app llama.cpp --exclude gh200 --arch arm64` (the llama.cpp training
data has no GH200 runs). GPU code is compiled by clang 22.1.8 in every build. `platform` in `session.json` is
`Neoverse-V2 + CUDA device`. 0 failed builds in all sessions. Baselines: `baselines/results/llama/*_gh200*.json`.

| GPU | Pretrained | Local model | Seed | Session | Best (tok/s) |
|---|---|---|---|---|---|
| GH200 | no-hardware-random-forest | smac-forest | 0 | active-20261226T042017066007Z | 1817.1 |
| GH200 | no-hardware-random-forest | smac-forest | 1 | active-20261226T042017066218Z | 1816.6 |
| GH200 | no-hardware-random-forest | smac-forest | 42 | active-20261226T042017066411Z | 1886.1 |
| GH200 | none | gaussian-process | 0 | active-20261226T041933917948Z | 1953.0 |
| GH200 | none | gaussian-process | 1 | active-20261226T041933917492Z | 1752.6 |
| GH200 | none | gaussian-process | 42 | active-20261226T041933917740Z | 1835.7 |

## GROMACS on GH200 (CSCS Daint)

Six sessions in `gromacs/clean/`, run natively on Daint nodes (4x GH200: Neoverse-V2 72-core CPU + H100, sm_90)
with `docker/sample.py` (`ACTIVE_SAMPLING_APP=gromacs`, `ACTIVE_SAMPLING_DEVICE=cuda`) inside the
`prgenv-gnu/26.9:v3` uenv (CUDA 13.4), one session per GH200 superchip, 25 steps, 2 initial, workload
`cuda:water_0096.tpr:50000`, 72 threads, metric ns/day (higher is better). Pretrained weights from
`active-sampling/student-cluster/train_local.py --app gromacs --exclude gh200 --arch arm64` (the GROMACS training
data has no GH200 runs). GPU code is compiled by clang 22.1.8 in every build. `platform` in `session.json` is
`Neoverse-V2 + CUDA device`. 0 failed builds in all sessions.

| GPU | Pretrained | Local model | Seed | Session | Best (ns/day) |
|---|---|---|---|---|---|
| GH200 | no-hardware-random-forest | smac-forest | 0 | active-20261228T133401039130Z | 539.5 |
| GH200 | no-hardware-random-forest | smac-forest | 1 | active-20261228T133401038949Z | 438.0 |
| GH200 | no-hardware-random-forest | smac-forest | 42 | active-20261228T133401039003Z | 531.7 |
| GH200 | none | gaussian-process | 0 | active-20261228T133356192314Z | 332.6 |
| GH200 | none | gaussian-process | 1 | active-20261228T133356192244Z | 497.1 |
| GH200 | none | gaussian-process | 42 | active-20261228T133356192191Z | 233.3 |

Baselines (`baselines/results/gromacs/*_gh200`): official clang 535.6, official nvcc 499.5, GPT-6.2 LLM (fixed)
491.8 ns/day.

## GROMACS on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Six sessions in `gromacs/clean/`, run with the `docker/gromacs.cpu.Dockerfile` image
(`EXCLUDE=i5-1038ng7`, no runs from this CPU in the training data), 25 steps, 2 initial,
CPU workload `water_0048.tpr`, 2000 steps, 1 warmup + 3 measured runs, metric ns/day,
8 threads. Baseline: `baselines/results/gromacs_official_i5-1038ng7_clang/` (official
clang build, same workload, **9.41 ns/day**). Scripts and patches used:
`gromacs/i5-1038ng7-setup/`.
LLM baseline (GPT-6.2 Medium, `llm_baseline/GPT_6.2_Medium/gromacs/intel-i5-1038ng7.json`):
`baselines/results/gromacs_gpt-6-2-medium_i5-1038ng7/`, **11.55 ns/day** (1.23x the official build), measured
2026-12-15 in the same image and the same way as the official baseline, with the config's options unchanged (as
`baselines/gromacs_slurm.py --custom`; it sets `GMX_USE_RDTSCP=OFF` itself) plus the local FFTW tarball. It built
without changes. The three measured runs are 13.00, 8.76 and 12.90 ns/day: the second was disturbed (the CPU
stayed at 100% speed and the 60 W charger was connected, so most likely background load), and the mean of the
three is reported as for every other run. A first attempt on a 30 W charger, with the CPU speed limit at
78-89% during the benchmark, gave 12.43, 12.27 and 12.17 (mean 12.29) and is not used.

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

## MILC (`su3_rhmd_hisq`, CPU) on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Six sessions in `milc/clean/` (`active-20261214T*`), run with the `docker/milc.cpu.Dockerfile` image as published
(`EXCLUDE=i5-1038ng7`; the MILC training data has no runs from this CPU, the build excluded 0 runs), 25 steps,
2 initial, workload 8^4 lattice, 1 trajectory of 10 MD steps, 5 measured runs, 8 OpenMP threads, metric
trajectories/s (higher is better). Unlike GROMACS, no workarounds and no change to the search space were needed.
Baselines with `baselines/milc_baseline.py --device cpu` in the same image (same workload):

- `baselines/results/milc/milc_official-clang_i5-1038ng7/`: official build, **0.0306 traj/s** (32.65 s)
- `baselines/results/milc/milc_gpt-6-2-medium_i5-1038ng7/`: GPT-6.2 Medium config for this CPU
  (`llm_baseline/GPT_6.2_Medium/milc/intel-i5-1038ng7.json`, built unchanged), **0.0396 traj/s** (25.25 s, 1.3x)
- `baselines/results/milc/milc_official-single-clang_i5-1038ng7/`: official build with `PRECISION=1`
  (`official@single`), **0.0547 traj/s** (18.29 s)
- `baselines/results/milc/milc_gpt-6-2-medium-single_i5-1038ng7/`: the GPT-6.2 config with `PRECISION=1`
  (`<config>@single`), **0.0541 traj/s** (18.47 s)

The single-precision baselines (as for the GPU baselines) were measured on 2026-12-15, the double-precision ones
on 2026-12-14; all four on the 60 W charger with 18-30% background CPU and the CPU at full speed.

Runner and baseline logs: `milc/i5-1038ng7-setup/`.

All six best builds are single precision (`PRECISION=1`, a tuned option of the space), so the fair comparison is
with the single-precision baselines; the double-precision columns are against the documented (double) builds.

| Pretrained | Local model | Seed | Session | Best (traj/s) | vs. official single | vs. LLM single | vs. official double | vs. LLM double | Failed builds |
|---|---|---|---|---|---|---|---|---|---|
| no-hardware-random-forest | smac-forest | 0 | active-20261214T091637477423Z | 0.1185 | 2.2x | 2.2x | 3.9x | 3.0x | 0 |
| no-hardware-random-forest | smac-forest | 1 | active-20261214T095259288465Z | 0.1217 | 2.2x | 2.2x | 4.0x | 3.1x | 0 |
| no-hardware-random-forest | smac-forest | 42 | active-20261214T104445930261Z | 0.0923 | 1.7x | 1.7x | 3.0x | 2.3x | 0 |
| none | gaussian-process | 0 | active-20261214T114702750571Z | 0.0845 | 1.5x | 1.6x | 2.8x | 2.1x | 0 |
| none | gaussian-process | 1 | active-20261214T125438313866Z | 0.0777 | 1.4x | 1.4x | 2.5x | 2.0x | 0 |
| none | gaussian-process | 42 | active-20261214T145423062820Z | 0.1028 | 1.9x | 1.9x | 3.4x | 2.6x | 0 |

Every session beats all four baselines. With pretraining the mean best is 0.1108 traj/s (2.0x the official
single-precision build), without it 0.0883 (1.6x); seed 42 is the only seed where the gaussian process ends ahead.
In single precision the LLM config is no faster than the official build (0.0541 vs. 0.0547); its 1.3x gain in
double precision does not carry over. Of the 150 session builds, 124 are single and 26 double precision; the best
double-precision session build reaches 0.0545 traj/s, 1.8x the official double-precision build.

Measurement conditions: Docker VM with 6 GB RAM and 8 CPUs, 60 W charger, runs one after another
(`run_milc.sh`, the same quiet-machine check as llama and GROMACS). Both baselines and the first two smac-forest
sessions started with 18-21% background CPU; the other four sessions started after the 20-minute wait with
166-481% background CPU (Docker's image scanner and macOS background work). The CPU speed limit was seen at 50%
(thermal) once between sessions; the next session waited until it was back at 100%. Run-to-run noise is high on
this laptop: median spread between the 5 measured runs 9.4%, more than 10% in 44% of the benchmarks (Ryzen 8845HS
laptop data: 13.5% / 70%; desktop Ryzens 1-2%). The 2-4x gains are far above this noise.

## MILC ablation (50% of the pretraining runs excluded) on GB10 and RTX 2080 Ti (student cluster)

Folder `ablation/<percent>_<exclusion seed>/milc/<gpu>/`: `50_0` = 50% of the raw training runs dropped with exclusion
seed 0, `50_1` = with exclusion seed 1 (`exclude_percent`, `exclude_seed` in `session.json`). Same setup as the twelve
MILC sessions above (`no-hardware-random-forest` + `smac-forest`, 25 steps, 2 initial, workload `cuda:16^4:10`, own
GPU excluded first, clang 22.1.8 for the GPU code), weights trained with
`setup_cluster.sh --app milc --pretrained no-hardware-random-forest --exclude-percent 50 --exclude-seed <0|1>` from the
`milc/results` of master 982c49727. The cut is per raw run, before repeated builds are averaged, so a little more
than half of the distinct builds stays:

| GPU | Exclusion seed | Raw runs kept | Distinct builds kept |
|---|---|---|---|
| GB10 | 0 | 1368/2791 (49.0%) | 981/1800 (54.5%) |
| GB10 | 1 | 1373/2791 (49.2%) | 997/1800 (55.4%) |
| 2080 Ti | 0 | 1372/2801 (49.0%) | 965/1812 (53.3%) |
| 2080 Ti | 1 | 1376/2801 (49.1%) | 980/1812 (54.1%) |

The dropped runs depend on the data snapshot: new runs in `milc/results` change the subset of a seed. 0 failed builds
in all sessions.

| GPU | Sampling seed | Exclusion seed | Session | Best (traj/s) | Full data, same sampling seed |
|---|---|---|---|---|---|
| GB10 | 0 | 0 | 50_0/milc/gb10/active-20261227T203447132635Z | 0.1817 | 0.1926 |
| GB10 | 1 | 0 | 50_0/milc/gb10/active-20261228T032439403782Z | 0.1826 | 0.1920 |
| GB10 | 0 | 1 | 50_1/milc/gb10/active-20261228T000151553215Z | 0.1913 | 0.1926 |
| GB10 | 1 | 1 | 50_1/milc/gb10/active-20261228T062103090728Z | 0.1926 | 0.1920 |
| 2080 Ti | 0 | 0 | 50_0/milc/2080ti/active-20261228T094701747301Z | 0.2326 | 0.2533 |
| 2080 Ti | 1 | 0 | 50_0/milc/2080ti/active-20261229T041226090230Z | 0.2193 | 0.2493 |
| 2080 Ti | 0 | 1 | 50_1/milc/2080ti/active-20261228T184946778355Z | 0.2324 | 0.2533 |
| 2080 Ti | 1 | 1 | 50_1/milc/2080ti/active-20261229T114528958513Z | 0.2307 | 0.2493 |

Full-data sessions: the table of the twelve MILC sessions above (seed 42 there: GB10 0.1824, 2080 Ti 0.2546).

## GROMACS ablation (50% of the pretraining runs excluded) on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Folder `ablation/<percent>_<exclusion seed>/gromacs/i5-1038ng7/`: `50_0` = 50% of the raw training runs dropped
with exclusion seed 0, `50_1` = with exclusion seed 1 (`exclude_percent`, `exclude_seed` in `session.json`). Same
setup as the GROMACS sessions on this laptop above (`no-hardware-random-forest` + `smac-forest`, 25 steps,
2 initial, `water_0048.tpr`, 1 warmup + 3 measured runs, 8 threads, this CPU excluded from the training data, the
same `-finline-functions`-only space and the same two `rdtscp` workarounds from `gromacs/i5-1038ng7-setup/`),
with the pretrained weights unchanged from the images
`ghcr.io/jakobklemm/dphpc26:gromacs-cpu-davide-no-hardware-random-forest-smac-forest-exclude-50-<0|1>`
(`sha256:4703a834…` and `sha256:a28b27cf…`). The four sessions ran one after another, (sampling seed, exclusion
seed) = (0,0), (1,0), (0,1), (1,1), on 2026-12-29/30. No SIGILL in any session.

| Sampling seed | Exclusion seed | Session | Best (ns/day) | vs. baseline | Failed builds | Full data, same sampling seed |
|---|---|---|---|---|---|---|
| 0 | 0 | 50_0/gromacs/i5-1038ng7/active-20261229T083310354809Z | 14.76 | +57% | 20 | 14.10 |
| 1 | 0 | 50_0/gromacs/i5-1038ng7/active-20261229T162034135422Z | 15.50 | +65% | 0 | 15.69 |
| 0 | 1 | 50_1/gromacs/i5-1038ng7/active-20261229T220742367408Z | 14.91 | +58% | 3 | 14.10 |
| 1 | 1 | 50_1/gromacs/i5-1038ng7/active-20261230T052149492237Z | 15.37 | +63% | 4 | 15.69 |

Baseline: official clang build, **9.41 ns/day**. Full-data sessions: the GROMACS table above (seed 42 there: 13.86).
With half of the data the best builds stay within 1-6% of the full-data results (above them for sampling seed 0,
below for seed 1).

All 27 failed builds are `-flto=full` links killed for lack of memory in the 6 GB Docker VM, as in the full-data
sessions; they count as steps. In session (0,0) the model kept proposing `-flto=full` configurations after step 9:
23 of its 25 builds asked for `-flto=full`, 20 failed, and steps 10-25 produced no new measurement (its best,
14.76, is from step 7, itself a `-flto=full` build that linked). Session (1,0) linked all 4 of its `-flto=full`
builds.

Measurement conditions: 60 W charger, battery 100%, CPU speed limit 100% at every start. Sessions (0,0) and (0,1)
started on a quiet machine (20-26% background CPU); (1,0) and (1,1) started after the 20-minute wait with 63-64%
background CPU (Docker VM, Avira scan service). In 11 of 73 benchmarked steps the three measured runs differ by
more than 10%.

## GROMACS ablation (50% of the pretraining runs excluded) on GB10 and RTX 2080 Ti (student cluster)

Folder `ablation/<percent>_<exclusion seed>/gromacs/<gpu>/`: `50_0` = 50% of the raw training runs dropped with
exclusion seed 0, `50_1` = with exclusion seed 1 (`exclude_percent`, `exclude_seed` in `session.json`). Same setup as
the full-data GROMACS sessions on these GPUs in `gromacs/clean/` (`no-hardware-random-forest` + `smac-forest`, 25
steps, 2 initial, workload `cuda:water_0096.tpr:50000`, 1 warmup + 3 measured runs, metric ns/day, own GPU excluded
first), started with `active-sampling/student-cluster/submit.sh --app gromacs --device <gb10|2080ti> --pretrained
no-hardware-random-forest --model smac-forest --seed <0|1> --exclude-percent 50 --exclude-seed <0|1>` from master
e9934a0ab. The cut is per raw run, before repeated builds are averaged:

| GPU | Exclusion seed | Raw runs kept |
|---|---|---|
| GB10 | 0 | 485/928 (52.3%) |
| GB10 | 1 | 454/928 (48.9%) |
| 2080 Ti | 0 | 526/995 (52.9%) |
| 2080 Ti | 1 | 489/995 (49.1%) |

| GPU | Sampling seed | Exclusion seed | Session | Node | Best (ns/day) | Failed builds | Full data, same sampling seed |
|---|---|---|---|---|---|---|---|
| GB10 | 0 | 0 | 50_0/gromacs/gb10/active-20261229T001749008179Z | spark03 | 251.1 | 0 | 250.2 |
| GB10 | 1 | 0 | 50_0/gromacs/gb10/active-20261229T021047660372Z | spark03 | 250.8 | 0 | 251.9 |
| GB10 | 0 | 1 | 50_1/gromacs/gb10/active-20261229T034743036503Z | spark03 | 251.2 | 0 | 250.2 |
| GB10 | 1 | 1 | 50_1/gromacs/gb10/active-20261229T145355726150Z | spark03 | 250.6 | 1 | 251.9 |
| 2080 Ti | 0 | 0 | 50_0/gromacs/2080ti/active-20261229T053859889783Z | node13 | 207.4 | 0 | 207.7 |
| 2080 Ti | 1 | 0 | 50_0/gromacs/2080ti/active-20261229T100336974756Z | node13 | 208.3 | 0 | 208.4 |
| 2080 Ti | 0 | 1 | 50_1/gromacs/2080ti/active-20261229T191320815136Z | node13 | 211.3 | 0 | 207.7 |
| 2080 Ti | 1 | 1 | 50_1/gromacs/2080ti/active-20261229T233833882978Z | node13 | 194.1 | 0 | 208.4 |

Full-data sessions in `gromacs/clean/`: GB10 seed 0 `active-20261209T112343939771Z` and seed 1
`active-20261229T172236218451Z`, both on spark03 (seed 1 was first run on spark01: `active-20261210T012304009865Z`,
228.4); 2080 Ti seed 0 `active-20261210T145543462870Z` and seed 1 `active-20261210T234127755874Z`, both on node13.

## llama.cpp ablation (50% of the pretraining runs excluded) on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Folder `ablation/<percent>_<exclusion seed>/llama/i5-1038ng7/`: `50_0` = 50% of the raw training runs dropped with
exclusion seed 0, `50_1` = with exclusion seed 1 (`exclude_percent`, `exclude_seed` in `session.json`). Same setup as
the llama sessions on this laptop above (`no-hardware-random-forest` + `smac-forest`, 25 steps, 2 initial, pp512 +
tg128, Qwen2.5-3B Q4_K_M, llama.cpp 922f53e, this CPU excluded with `exclude = i5-1038ng7`), images
`ghcr.io/jakobklemm/dphpc26:llama-cpu-davide-no-hardware-random-forest-smac-forest-exclude-50-<0|1>` as rebuilt by
8d6fddb45 (`sha256:ccaa056f…` and `sha256:96236609…`; the first build of these tags had no `exclude`, so half of
`llama/results/intel-i5-1038ng7/` was in the training data, and was not used). The four sessions ran one after
another, (sampling seed, exclusion seed) = (0,0), (1,0), (0,1), (1,1), on 2026-12-31/2027-01-01. 0 failed builds,
no SIGILL.

Best = the session metric: 640 tokens over the total time of pp512 + tg128 (official baseline
`llama_official_i5-1038ng7.json`: 51.02 / 10.07 tok/s = **28.14**; LLM baseline 95.06 / 15.23 = 46.41).

| Sampling seed | Exclusion seed | Session | Best (tok/s) | Best step pp512 / tg128 | vs. official | Full data, same sampling seed |
|---|---|---|---|---|---|---|
| 0 | 0 | 50_0/llama/i5-1038ng7/active-20261231T173954910787Z | 47.96 | 96.56 / 15.92 | +70% | 31.28 |
| 1 | 0 | 50_0/llama/i5-1038ng7/active-20261231T193646623919Z | 37.33 | 84.07 / 11.59 | +33% | 29.33 |
| 0 | 1 | 50_1/llama/i5-1038ng7/active-20261231T220848594899Z | 45.77 | 95.13 / 14.88 | +63% | 31.28 |
| 1 | 1 | 50_1/llama/i5-1038ng7/active-20270101T001611232258Z | 45.89 | 93.94 / 15.12 | +63% | 29.33 |

Full-data sessions: the llama table above (seed 42 there: 31.49). They are not directly comparable: they ran with
the Docker VM at 8 GB, the host swapping and tg128 often at 2-3 tok/s; these sessions ran with the VM at 6 GB
(8 CPUs) and tg128 at 11.6-15.9 tok/s in the best steps. The higher numbers here most likely reflect the
quieter machine more than the smaller training set.

Measurement conditions: CPU speed limit 100% at every start. (0,0) started after the 20-minute wait with 60%
background CPU and the battery at 39% (60 W charger, charging). (1,0) started on a quiet machine (22%). (0,1)
started after the wait with 63% background CPU; the charger was found disconnected during it (at 23:47), so part
of it ran on battery. (1,1) ran on a 30 W charger (battery 81% at the start, 30% background CPU), by choice. In 24 of 100 benchmarked steps pp512 or tg128 varied by more than 10% between repetitions.

## MILC ablation (50% of the pretraining runs excluded) on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Folder `ablation/<percent>_<exclusion seed>/milc/i5-1038ng7/`: `50_0` = 50% of the raw training runs dropped with
exclusion seed 0, `50_1` = with exclusion seed 1 (`exclude_percent`, `exclude_seed` in `session.json`). Same setup as
the MILC sessions on this laptop above (`no-hardware-random-forest` + `smac-forest`, 25 steps, 2 initial, 8^4
lattice, 1 trajectory of 10 MD steps, 5 measured runs, 8 OpenMP threads), images
`ghcr.io/jakobklemm/dphpc26:milc-cpu-davide-no-hardware-random-forest-smac-forest-exclude-50-<0|1>`
(`sha256:cf9bd3e7…` and `sha256:5a1896fe…`, built 2026-12-27; same `space.json` as the full-data image). These images
have `exclude: null`, which is correct here: `milc/results` has no runs from this CPU, so there is nothing to exclude.
The four sessions ran one after another, (sampling seed, exclusion seed) = (0,0), (1,0), (0,1), (1,1), on
2027-01-01. 0 failed builds in all sessions; all four best builds are single precision (`PRECISION=1`), OpenMP on,
`KS_MULTICG=HYBRID`.

Baselines as above: official single **0.0547**, LLM single 0.0541, official double 0.0306, LLM double 0.0396 traj/s.

| Sampling seed | Exclusion seed | Session | Best (traj/s) | Best step | `-march` of best | vs. official single | vs. official double | Full data, same sampling seed |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 50_0/milc/i5-1038ng7/active-20270101T094441717579Z | 0.1301 | 20 | x86-64-v3 | 2.4x | 4.3x | 0.1185 |
| 1 | 0 | 50_0/milc/i5-1038ng7/active-20270101T101341336493Z | 0.1256 | 11 | x86-64-v3 | 2.3x | 4.1x | 0.1217 |
| 0 | 1 | 50_1/milc/i5-1038ng7/active-20270101T104203227047Z | 0.0939 | 11 | x86-64 | 1.7x | 3.1x | 0.1185 |
| 1 | 1 | 50_1/milc/i5-1038ng7/active-20270101T114119164230Z | 0.0944 | 4 | x86-64 | 1.7x | 3.1x | 0.1217 |

Full-data sessions: the MILC table on this laptop above (seed 42 there: 0.0923). All four ablation sessions beat
every baseline. With exclusion seed 0 both sessions end slightly above the full-data ones (+10% and +3%, within the
run-to-run noise); with exclusion seed 1 both end about 22% below. The difference follows the target ISA the
pretrained model steers towards: every build of the two exclusion-seed-0 sessions used `-march=x86-64-v3`, while the
exclusion-seed-1 sessions never benchmarked an `x86-64-v3` build and mostly stayed on plain `-march=x86-64`. The
(0,1) session ran on a quiet machine, so its lower result is not a measurement artifact.

Measurement conditions: Docker VM with 6 GB RAM and 8 CPUs, 60 W charger, battery 100% and CPU speed limit 100% at
every start. (0,0), (1,0) and (0,1) started with 19-23% background CPU; (1,1) started after the 20-minute wait with
70% background CPU. Median spread between the 5 measured runs 8.1%, more than 10% in 32 of 100 benchmarked steps.

## MILC (`su3_rhmd_hisq`, CPU) on AMD EPYC 7742 (CSCS Eiger, 2 sockets, 128 cores)

Six sessions in `milc/clean/` (`active-20261216T*`), each on one Eiger node, run with the published images
`milc-cpu-davide-no-hardware-random-forest-smac-forest` and `milc-cpu-davide-none-gaussian-process` through the CSCS
Container Engine (`active-sampling/cscs-eiger/milc_eiger.sbatch`, job logs in `active-sampling/cscs-eiger/logs/`),
25 steps, 2 initial, workload 8^4 lattice, 1 trajectory of 10 MD steps, 5 measured runs, 128 OpenMP threads
(physical cores), 256 compile jobs, metric trajectories/s (higher is better). No exclusion needed: the training data
has no runs from this CPU (the Ryzen 9 3900X runs have the same Zen 2 core but are another machine). One change to
the search space: `-march=x86-64-v4` removed, because Zen 2 has no AVX-512 and such builds would stop with SIGILL
(recorded in each session's `space_override.json`). The six sessions ran at the same time on separate nodes on
2026-12-16 and took 19-27 minutes each. Run-to-run noise is low: median spread between the 5 measured runs 2.5%,
none above 10%.

Baselines with `baselines/milc_baseline.py --device cpu` in the same image
(`active-sampling/cscs-eiger/milc_eiger_baseline.sbatch`), same workload:

- `baselines/results/milc/milc_official-clang_epyc-7742/`: official build, **0.0580 traj/s** (17.23 s)
- `baselines/results/milc/milc_official-single-clang_epyc-7742/`: official build with `PRECISION=1`
  (`official@single`), **0.0702 traj/s** (14.24 s)

No GPT-6.2 config exists for this CPU. As on the i5, the official CPU build is MILC's Makefile default without
OpenMP, so it runs on 1 thread (`n_threads` in `benchmark.json`); every best session build uses OpenMP on 128 threads.

| Pretrained | Local model | Seed | Session | Best (traj/s) | vs. official single | vs. official double | Failed builds |
|---|---|---|---|---|---|---|---|
| no-hardware-random-forest | smac-forest | 0 | active-20261216T080230173563Z | 0.1847 | 2.6x | 3.2x | 0 |
| no-hardware-random-forest | smac-forest | 1 | active-20261216T081133737094Z | 0.1846 | 2.6x | 3.2x | 0 |
| no-hardware-random-forest | smac-forest | 42 | active-20261216T081135861684Z | 0.1847 | 2.6x | 3.2x | 0 |
| none | gaussian-process | 0 | active-20261216T081155421599Z | 0.1857 | 2.6x | 3.2x | 0 |
| none | gaussian-process | 1 | active-20261216T081154478714Z | 0.1913 | 2.7x | 3.3x | 0 |
| none | gaussian-process | 42 | active-20261216T081154650947Z | 0.1311 | 1.9x | 2.3x | 0 |

Every session beats both baselines. With pretraining all three seeds end at 0.1846-0.1847 traj/s (2.6x the
official single-precision build); without it 0.1311-0.1913 (mean 0.1694, 2.4x). Gaussian-process seed 42 stayed in
double precision for all 25 builds. Of the 150 session builds, 118 are single and 32 double precision; the best
double-precision build reaches 0.1634 traj/s, 2.8x the official double-precision build.

## llama.cpp (CPU) on AMD EPYC 7742 (CSCS Eiger, 2 sockets, 128 cores)

Six sessions in `llama/clean/` (`active-20261216T09*`), each on one Eiger node, run with the published images
`llama-cpu-davide-no-hardware-random-forest-smac-forest` and `llama-cpu-davide-none-gaussian-process` through the
CSCS Container Engine (`active-sampling/cscs-eiger/llama_eiger.sbatch`, job logs in `active-sampling/cscs-eiger/logs/`),
25 steps, 2 initial, workload pp512 + tg128, Qwen2.5-3B Q4_K_M, llama.cpp 922f53e (the image's `LLAMA_COMMIT`;
`build_commit` in `benchmark.json` reads `unknown`), 3 repetitions,
128 threads (llama-bench default on this node), 256 compile jobs, metric tokens/s over the whole workload (higher is
better). No exclusion needed: the training data has no runs from this CPU (the Ryzen 9 3900X runs have the same
Zen 2 core but are another machine). Changes to the search space: the values that need AVX-512, which Zen 2 lacks
(`-march=x86-64-v4`, `-mprefer-vector-width=512`, `GGML_AVX512*=ON`, from the tables of
`llama/filter_llama_performance_flags.py`), are removed (recorded in each session's `space_override.json`). The six
sessions ran at the same time on separate nodes on 2026-12-16 and took 41-61 minutes each. Run-to-run noise is low:
median spread between the 3 repetitions 1.2%, above 10% in 9% of the tests (max 15.8%).

No baselines on this CPU yet (no official or GPT-6.2 llama build measured on Eiger).

| Pretrained | Local model | Seed | Session | Best (tok/s) | pp512 / tg128 of best | Best at step | Failed builds |
|---|---|---|---|---|---|---|---|
| no-hardware-random-forest | smac-forest | 0 | active-20261216T090323521608Z | 64.06 | 465.2 / 14.4 | 11 | 0 |
| no-hardware-random-forest | smac-forest | 1 | active-20261216T090331498598Z | 58.61 | 448.2 / 13.1 | 2 | 0 |
| no-hardware-random-forest | smac-forest | 42 | active-20261216T090657409140Z | 63.21 | 426.7 / 14.3 | 3 | 0 |
| none | gaussian-process | 0 | active-20261216T090839546360Z | 61.51 | 449.7 / 13.8 | 4 | 0 |
| none | gaussian-process | 1 | active-20261216T090838828991Z | 59.56 | 495.7 / 13.2 | 22 | 0 |
| none | gaussian-process | 42 | active-20261216T090838183112Z | 60.84 | 398.9 / 13.9 | 12 | 0 |

All six sessions end within 58.6-64.1 tok/s (first builds 48.7-62.1). tg128 (13-14 tok/s, memory-bound) makes up
most of the workload time, so the metric moves little although pp512 varies more (399-496 tok/s among the best
builds). Steps without a `benchmark.json` are predictions of an already measured build (`reused.json`), not failures.
