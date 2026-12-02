# LLM baseline

## PROPOSE prompt

```text
Recommend the fastest build of the specified application for the supplied system and workload.
Return only compact JSON: {"config": {option: value}}. Do not compile or run anything. Assume the clang or clang++ compiler.
```

## Application-specific prompt preambles

Copy the paragraph for your application and paste it above the PROPOSE prompt.

### llama.cpp

For the analysis below, use [the llama.cpp source tree at commit `922f53ed33365630999867c218fefef9a3d9fd22`](https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22).

### GROMACS

For the analysis below, use [the GROMACS 2026.4 source tree at commit `6c69f720aa7378fddfee67f99d51aff21ccfb0a2`](https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2).

### MILC

For the analysis below, use [the MILC source tree at commit `551dc47950876bda2ff784dde86eff0d861b6997`](https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997).

### WarpX

For the analysis below, use [the WarpX source tree at commit `2bb8b5011038e16901afd7383e67a2ea1184ccb6`](https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6).
