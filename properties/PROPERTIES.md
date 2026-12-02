# Extract Application Properties

## Schema
```json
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
```

## Prompt
```md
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
The compile flags that will be used are not known, you can't assume they will be what you consider 'optimal' for this system. If the value of a system property is entirely dependent on the compile flags state it as 'variable'. If its only slightly impacted or mostly unrelated to the flags output the best estimate from the available options. If the option doesn't apply at all or doesn't make any sense to talk about in the context of this application output 'unknown'.
Only produce this json, nothing else. 
```
