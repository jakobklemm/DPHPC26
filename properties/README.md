# LLM Generated Codebase Analysis

This prompt is meant for an agent like Claude Code, Codex, etc.

Copy the full prompt block for your application.

The mapping of each application's build options onto shared abstract flags (`abstract_flags/abstract_flags_schema.json`) has its own prompt: [ABSTRACT_FLAGS_PROMPT.md](abstract_flags/ABSTRACT_FLAGS_PROMPT.md).

## llama.cpp

```text
Use the llama.cpp source tree at commit 922f53ed33365630999867c218fefef9a3d9fd22.
https://github.com/ggml-org/llama.cpp/tree/922f53ed33365630999867c218fefef9a3d9fd22

Analyze this codebase. The goal is to extract common properties from HPC applications. You can use commands to analyze the system this is running on. You cannot run or compile the program. Just based on the source code produce a json document of the following structure:
{
  "arithmetic_intensity": "variable", // "unknown", "variable", or a numeric value
  "memory_access_pattern": "random", // "unknown", "variable", or [streaming, stride, random, scatter_gather]
  "precision": "fp32", // "unknown", "variable", or [fp32, fp64, fp16, bf16]
  "model": "step", // "unknown", "variable", or [step, continuous]
  "synchronization": "locks", // "unknown", "variable", or [barriers, locks, atomics, lock-free]
  "code_size": 1234, // "unknown", "variable", or a numeric value
  "code_structure": "modular", // "unknown", "variable", or [modular, monolith, plugins]
  "linking": "static", // "unknown", "variable", or [static, dynamic]
  "working_set": 1380, // "unknown", "variable", or a numeric value in KB
  "structure": "aos" // "unknown", "variable", or [aos, soa, grid]
}
Only produce this json, nothing else. The compile flags that will be used are not known, you can't assume they will be what you consider 'optimal' for this system. If the value of a system property is entirely dependent on the compile flags state it as 'variable'. If its only slightly impacted or mostly unrelated to the flags output the best estimate from the available options. If the option doesn't apply at all or doesn't make any sense to talk about in the context of this application output 'unknown'.
```

## GROMACS

```text
Use the GROMACS 2026.4 source tree at commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2.
https://github.com/gromacs/gromacs/tree/6c69f720aa7378fddfee67f99d51aff21ccfb0a2

Analyze this codebase. The goal is to extract common properties from HPC applications. You can use commands to analyze the system this is running on. You cannot run or compile the program. Just based on the source code produce a json document of the following structure:
{
  "arithmetic_intensity": "variable", // "unknown", "variable", or a numeric value
  "memory_access_pattern": "random", // "unknown", "variable", or [streaming, stride, random, scatter_gather]
  "precision": "fp32", // "unknown", "variable", or [fp32, fp64, fp16, bf16]
  "model": "step", // "unknown", "variable", or [step, continuous]
  "synchronization": "locks", // "unknown", "variable", or [barriers, locks, atomics, lock-free]
  "code_size": 1234, // "unknown", "variable", or a numeric value
  "code_structure": "modular", // "unknown", "variable", or [modular, monolith, plugins]
  "linking": "static", // "unknown", "variable", or [static, dynamic]
  "working_set": 1380, // "unknown", "variable", or a numeric value in KB
  "structure": "aos" // "unknown", "variable", or [aos, soa, grid]
}
Only produce this json, nothing else. The compile flags that will be used are not known, you can't assume they will be what you consider 'optimal' for this system. If the value of a system property is entirely dependent on the compile flags state it as 'variable'. If its only slightly impacted or mostly unrelated to the flags output the best estimate from the available options. If the option doesn't apply at all or doesn't make any sense to talk about in the context of this application output 'unknown'.
```

## MILC

```text
Use the MILC source tree at commit 551dc47950876bda2ff784dde86eff0d861b6997.
https://github.com/milc-qcd/milc_qcd/tree/551dc47950876bda2ff784dde86eff0d861b6997

Analyze this codebase. The goal is to extract common properties from HPC applications. You can use commands to analyze the system this is running on. You cannot run or compile the program. Just based on the source code produce a json document of the following structure:
{
  "arithmetic_intensity": "variable", // "unknown", "variable", or a numeric value
  "memory_access_pattern": "random", // "unknown", "variable", or [streaming, stride, random, scatter_gather]
  "precision": "fp32", // "unknown", "variable", or [fp32, fp64, fp16, bf16]
  "model": "step", // "unknown", "variable", or [step, continuous]
  "synchronization": "locks", // "unknown", "variable", or [barriers, locks, atomics, lock-free]
  "code_size": 1234, // "unknown", "variable", or a numeric value
  "code_structure": "modular", // "unknown", "variable", or [modular, monolith, plugins]
  "linking": "static", // "unknown", "variable", or [static, dynamic]
  "working_set": 1380, // "unknown", "variable", or a numeric value in KB
  "structure": "aos" // "unknown", "variable", or [aos, soa, grid]
}
Only produce this json, nothing else. The compile flags that will be used are not known, you can't assume they will be what you consider 'optimal' for this system. If the value of a system property is entirely dependent on the compile flags state it as 'variable'. If its only slightly impacted or mostly unrelated to the flags output the best estimate from the available options. If the option doesn't apply at all or doesn't make any sense to talk about in the context of this application output 'unknown'.
```

## WarpX

```text
Use the WarpX source tree at commit 2bb8b5011038e16901afd7383e67a2ea1184ccb6.
https://github.com/BLAST-WarpX/warpx/tree/2bb8b5011038e16901afd7383e67a2ea1184ccb6

Analyze this codebase. The goal is to extract common properties from HPC applications. You can use commands to analyze the system this is running on. You cannot run or compile the program. Just based on the source code produce a json document of the following structure:
{
  "arithmetic_intensity": "variable", // "unknown", "variable", or a numeric value
  "memory_access_pattern": "random", // "unknown", "variable", or [streaming, stride, random, scatter_gather]
  "precision": "fp32", // "unknown", "variable", or [fp32, fp64, fp16, bf16]
  "model": "step", // "unknown", "variable", or [step, continuous]
  "synchronization": "locks", // "unknown", "variable", or [barriers, locks, atomics, lock-free]
  "code_size": 1234, // "unknown", "variable", or a numeric value
  "code_structure": "modular", // "unknown", "variable", or [modular, monolith, plugins]
  "linking": "static", // "unknown", "variable", or [static, dynamic]
  "working_set": 1380, // "unknown", "variable", or a numeric value in KB
  "structure": "aos" // "unknown", "variable", or [aos, soa, grid]
}
Only produce this json, nothing else. The compile flags that will be used are not known, you can't assume they will be what you consider 'optimal' for this system. If the value of a system property is entirely dependent on the compile flags state it as 'variable'. If its only slightly impacted or mostly unrelated to the flags output the best estimate from the available options. If the option doesn't apply at all or doesn't make any sense to talk about in the context of this application output 'unknown'.
```
