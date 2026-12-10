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
