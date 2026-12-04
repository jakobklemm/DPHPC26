# LLM baseline

> [!CAUTION]
> You must attach the matching hardware JSON from [`hardwares/`](hardwares/) to the LLM conversation or paste its contents alongside the prompt before submitting it.

Copy the full prompt block for your application. Assumed workloads use the problem size of an existing benchmark.

## llama.cpp

```text
Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.
https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22

Jakob’s GTX 1660 Ti, NVIDIA GB10, NVIDIA RTX 5060 Ti, and Sonja’s Ryzen 7 8845HS all use Qwen2.5-3B-Instruct Q4_K_M. llama-bench processes 512 prompt tokens (pp512) and generates 128 tokens (tg128) in separate tests.

Recommend the fastest build of the specified application for the supplied system and workload.
Return only compact JSON: {"config": {option: value}}. Do not compile or run anything. Assume the clang or clang++ compiler. Create one JSON per hardware and write above each JSON for which HW it is.
```

## GROMACS

```text
Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.
https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2

Use the workload that matches the supplied hardware description.
- NVIDIA GB10, NVIDIA RTX 5060 Ti, and Jakob’s GTX 1660 Ti use water_0096.tpr with 96,000 water atoms and 50,000 molecular dynamics steps.
- Sonja’s Ryzen 7 8845HS uses water_0048.tpr with 48,000 water atoms and 2,000 molecular dynamics steps.

Recommend the fastest build of the specified application for the supplied system and workload.
Return only compact JSON: {"config": {option: value}}. Do not compile or run anything. Assume the clang or clang++ compiler. Create one JSON per hardware and write above each JSON for which HW it is.
```

[GB10 benchmark](../gromacs/results/GB10_README.md#hardware-and-software) · [RTX 5060 Ti benchmark](../gromacs/results/5060TI_CLANG_README.md#benchmark) · [CPU workload reference](../gromacs/results/5060TI_README.md#two-measurements-per-build-new)

## MILC

```text
Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.
https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997

Every run uses su3_rhmd_hisq for one HISQ RHMC trajectory of 10 molecular dynamics steps, starting from a thermalized lattice.
- Sonja’s Ryzen 7 8845HS runs native MILC on the CPU with an 8 × 8 × 8 × 8 lattice (4,096 sites).
- NVIDIA GB10, NVIDIA RTX 5060 Ti, and Jakob’s GTX 1660 Ti run MILC with QUDA/CUDA on a 16 × 16 × 16 × 16 lattice (65,536 sites).

Recommend the fastest build of the specified application for the supplied system and workload.
Return only compact JSON: {"config": {option: value}}. Do not compile or run anything. Assume the clang or clang++ compiler. Create one JSON per hardware and write above each JSON for which HW it is.
```

[MILC CPU benchmark](../milc/README.md) · [MILC GPU benchmark](../milc/student-cluster/README.md#what-one-configuration-does)

## WarpX

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

Jakob’s GTX 1660 Ti, NVIDIA GB10, NVIDIA RTX 5060 Ti, and Sonja’s Ryzen 7 8845HS use a 3D uniform thermal plasma with a 64 × 64 × 64 grid and 2,097,152 electrons for 20 time steps.

Recommend the fastest build of the specified application for the supplied system and workload.
Return only compact JSON: {"config": {option: value}}. Do not compile or run anything. Assume the clang or clang++ compiler. Create one JSON per hardware and write above each JSON for which HW it is.
```

[WarpX benchmark input](../warpx/inputs_bench_3d)
