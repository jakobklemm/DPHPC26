# LLM baseline

> [!CAUTION]
> Attach the matching hardware JSON to the LLM conversation or paste its contents alongside the prompt before submitting it.

## Hardware targets

- [NVIDIA GH200](hardwares/nvidia-gh200.json)
- [NVIDIA GB10](hardwares/nvidia-gb10.json)
- [NVIDIA GeForce RTX 2080 Ti](hardwares/nvidia-rtx-2080-ti.json)
- [NVIDIA GeForce GTX 1660 Ti](hardwares/nvidia-gtx-1660-ti.json)
- [Intel Core i5-1038NG7](hardwares/intel-i5-1038ng7.json)
- [AMD Ryzen 7 8845HS](hardwares/amd-ryzen-7-8845hs.json)

Copy the prompt under your application and hardware headings.

## llama.cpp

### NVIDIA GH200

```text
Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.
https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22

The benchmark uses Qwen2.5-3B-Instruct Q4_K_M with separate llama-bench tests for 512 prompt tokens (pp512) and 128 generated tokens (tg128). Use the CUDA backend.

Target one NVIDIA GH200 120GB superchip (Neoverse-V2 CPU, CUDA compute capability 9.0) on the four-GPU Daint node.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GB10

```text
Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.
https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22

The benchmark uses Qwen2.5-3B-Instruct Q4_K_M with separate llama-bench tests for 512 prompt tokens (pp512) and 128 generated tokens (tg128). Use the CUDA backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce RTX 2080 Ti

```text
Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.
https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22

The benchmark uses Qwen2.5-3B-Instruct Q4_K_M with separate llama-bench tests for 512 prompt tokens (pp512) and 128 generated tokens (tg128). Use the CUDA backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce GTX 1660 Ti

```text
Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.
https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22

The benchmark uses Qwen2.5-3B-Instruct Q4_K_M with separate llama-bench tests for 512 prompt tokens (pp512) and 128 generated tokens (tg128). Use the CUDA backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### Intel Core i5-1038NG7

```text
Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.
https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22

The benchmark uses Qwen2.5-3B-Instruct Q4_K_M with separate llama-bench tests for 512 prompt tokens (pp512) and 128 generated tokens (tg128). Both tests use the CPU with zero GPU layers.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

## GROMACS

[GB10 benchmark](../gromacs/results/GB10_CLANG_README.md#hardware-and-software) · [RTX 2080 Ti benchmark](../gromacs/student-cluster/README.md#what-one-configuration-does) · [CPU workload reference](../gromacs/results/M1MAX_CPU_README.md#benchmark)

### NVIDIA GH200

```text
Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.
https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2

Use the CUDA backend with water_0096.tpr (96,000 water atoms) for 50,000 molecular dynamics steps.

Target one NVIDIA GH200 120GB superchip (Neoverse-V2 CPU, CUDA compute capability 9.0) on the four-GPU Daint node.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GB10

```text
Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.
https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2

Use the CUDA backend with water_0096.tpr (96,000 water atoms) for 50,000 molecular dynamics steps.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce RTX 2080 Ti

```text
Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.
https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2

Use the CUDA backend with water_0096.tpr (96,000 water atoms) for 50,000 molecular dynamics steps.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce GTX 1660 Ti

```text
Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.
https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2

Use the CUDA backend with water_0096.tpr (96,000 water atoms) for 50,000 molecular dynamics steps.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### Intel Core i5-1038NG7

```text
Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.
https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2

The benchmark uses water_0048.tpr (48,000 water atoms) for 2,000 molecular dynamics steps. Nonbonded interactions, PME, bonded interactions, and updates all use the CPU.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

## MILC

[MILC GPU benchmark](../milc/student-cluster/README.md#what-one-configuration-does) · [MILC CPU benchmark](../milc/README.md)

### NVIDIA GH200

```text
Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.
https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997

The benchmark uses su3_rhmd_hisq for one HISQ RHMC trajectory of 10 molecular dynamics steps, starting from a thermalized lattice. Use MILC with QUDA/CUDA on a 16 × 16 × 16 × 16 lattice (65,536 sites).

Target one NVIDIA GH200 120GB superchip (Neoverse-V2 CPU, CUDA compute capability 9.0) on the four-GPU Daint node.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GB10

```text
Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.
https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997

The benchmark uses su3_rhmd_hisq for one HISQ RHMC trajectory of 10 molecular dynamics steps, starting from a thermalized lattice. Use MILC with QUDA/CUDA on a 16 × 16 × 16 × 16 lattice (65,536 sites).

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce RTX 2080 Ti

```text
Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.
https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997

The benchmark uses su3_rhmd_hisq for one HISQ RHMC trajectory of 10 molecular dynamics steps, starting from a thermalized lattice. Use MILC with QUDA/CUDA on a 16 × 16 × 16 × 16 lattice (65,536 sites).

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce GTX 1660 Ti

```text
Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.
https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997

The benchmark uses su3_rhmd_hisq for one HISQ RHMC trajectory of 10 molecular dynamics steps, starting from a thermalized lattice. Use MILC with QUDA/CUDA on a 16 × 16 × 16 × 16 lattice (65,536 sites).

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### Intel Core i5-1038NG7

```text
Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.
https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997

The benchmark uses su3_rhmd_hisq for one HISQ RHMC trajectory of 10 molecular dynamics steps, starting from a thermalized lattice. Use a native CPU build of MILC with an 8 × 8 × 8 × 8 lattice (4,096 sites).

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

## WarpX

[WarpX benchmark input](../warpx/inputs_bench_3d)

### NVIDIA GH200

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

The benchmark simulates a 3D uniform thermal plasma with a 64 × 64 × 64 grid and 2,097,152 electrons for 20 time steps. Use the CUDA backend.

Target one NVIDIA GH200 120GB superchip (Neoverse-V2 CPU, CUDA compute capability 9.0) on the four-GPU Daint node.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GB10

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

The benchmark simulates a 3D uniform thermal plasma with a 64 × 64 × 64 grid and 2,097,152 electrons for 20 time steps. Use the CUDA backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce RTX 2080 Ti

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

The benchmark simulates a 3D uniform thermal plasma with a 64 × 64 × 64 grid and 2,097,152 electrons for 20 time steps. Use the CUDA backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### NVIDIA GeForce GTX 1660 Ti

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

The benchmark simulates a 3D uniform thermal plasma with a 64 × 64 × 64 grid and 2,097,152 electrons for 20 time steps. Use the CUDA backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### Intel Core i5-1038NG7

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

The benchmark simulates a 3D uniform thermal plasma with a 64 × 64 × 64 grid and 2,097,152 electrons for 20 time steps. Use the OpenMP CPU backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```

### AMD Ryzen 7 8845HS

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

The benchmark simulates a 3D uniform thermal plasma with a 64 × 64 × 64 grid and 2,097,152 electrons for 20 time steps. Use the OpenMP CPU backend.

Recommend the fastest build for the supplied system and workload using clang or clang++. Do not compile or run anything. Return only one compact JSON object in the following format.

{"config": {option: value}}
```
