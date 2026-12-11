# Active sampling results

For each application always separate results in 
- Clean: Actually usable results that were recorded in a real deployment on new, never before seen hardware
- Contaminated: The training data contained this hardware already, results only for testing, not meaningful for evaluation

## llama.cpp on Intel i5-1038NG7 (MacBook Pro 13" 2020, 16 GB)

Six sessions in `llama/clean/`, run with the `docker/llama.cpp.cpu.Dockerfile` image
(`EXCLUDE=i5-1038ng7`, so no runs from this CPU were in the training data), 25 steps,
2 initial, workload pp512 + tg128, Qwen2.5-3B Q4_K_M. Baseline:
`baselines/results/llama_official_i5-1038ng7.json` (pp512 51.02, tg128 10.07 tok/s).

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
