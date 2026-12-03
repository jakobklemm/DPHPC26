# Abstract Build Flags Prompt

Maps an application's build options onto the abstract flags of `abstract_flags_schema.json`, which mean the same in every application (fused kernels, SIMD width, LTO, GPU graphs, ...).
The transfer model (`ml/concepts.py`, `--transfer application`) reads every measured build of every application as these abstract values, so that an effect learned on one application applies to another, also to a new one.

This prompt is meant for an agent like Claude Code, Codex, etc. that can read the application's source.

1. Print the full prompt for an application: it inserts the source, the application's `flags.json` and the schema into the template below.
   ```sh
   python properties/abstract_flags/abstract_flags_prompt.py llama      # llama, gromacs, milc, warpx
   # a new application:
   python properties/abstract_flags/abstract_flags_prompt.py myapp --flags myapp/flags.json \
       --source "Use the MyApp source tree at commit <sha>. https://github.com/<org>/<repo>/tree/<sha>"
   ```
2. Give it to the agent and save its answer as `properties/abstract_flags/<model>/<application>.json` (e.g. `properties/GPT_6.2_Medium/abstract_flags/llama.json`), next to the application properties of the same model. Do this for every application, each in a fresh session.
3. Check them: `python properties/abstract_flags/abstract_flags_check.py properties/abstract_flags/<model>`.
   It reports invalid files, options or values that flags.json does not know, options that are neither mapped nor listed as unmapped, the values the measured builds get per abstract flag, and which abstract flags several applications share.
4. Review all applications together (each was mapped on its own, so the same mechanism can end up under different abstract flags): print the review prompt and give it to an agent that can edit the files, also after adding a new application.
   ```sh
   python properties/abstract_flags/abstract_flags_prompt.py --review properties/abstract_flags/<model>
   ```
   Then run the check of step 3 again.

The schema's descriptions are what keeps the applications consistent: when the review finds a mechanism the descriptions do not settle, extend the description in `abstract_flags_schema.json` and not only the files.

## Template (one application)

`{SOURCE}`, `{FLAGS}` and `{SCHEMA}` are filled in by `abstract_flags_prompt.py`.

```text
{SOURCE}

Analyze this codebase. The goal is to map the application's build options onto abstract build flags that mean the same in every HPC application, so that a performance model trained on other applications transfers to this one. The same prompt is run for every application, each on its own; the mapping only transfers if the same mechanism gets the same abstract flag and value everywhere, so follow the schema's descriptions exactly, not the option names or your own idea of a flag. You can read the source and use commands to inspect it. You cannot run or compile the program.

These are the build options that are varied, with their possible values (flags.json, merged over its variants for different machines and compilers; "device" groups backend-specific options, "compiler" and "cuda_compiler" are compiler flags passed to every compilation unit):
<flags.json>
{FLAGS}
</flags.json>

These are the abstract flags, grouped in categories, each with a description of the mechanism and the meaning of each allowed value (abstract_flags_schema.json):
<schema>
{SCHEMA}
</schema>

For every abstract flag that one or more options of flags.json control, state for each of its values which concrete settings give it. Produce a JSON document of this structure:
{
  "application": "<application name>",
  "source": "<repository and commit you analyzed>",
  "<category of the schema>": {
    "<abstract flag>": {
      "requires": {<settings>},                 // optional
      "unless": [{<settings>}, ...],            // optional
      "values": {
        "<abstract value>": {<settings>} or [{<settings>}, ...],
        ...
      },
      "evidence": "<file:line in the source that decides this; one sentence why>"
    },
    ...
  },
  ...,
  "unmapped": {"<option>": "<one sentence: why no abstract flag fits>", ...}
}

Settings:
- {"<option>": "<value>", ...}: all of them must hold. Options and values are spelled exactly as in flags.json.
- A value may be a list, ["ON", "default"]: one of them must hold.
- "default" stands for a build that does not pass the option at all. Read the option's real default from the build system (CMake option() and set(... CACHE ...), Makefile variables, configure scripts) and list "default" under the abstract value that default gives. A default can depend on other options (e.g. instruction set switches that are ON only when native tuning is OFF): then write the settings that decide it.
- The measured builds record an option that was not passed with its default value, and an option without effect in the build (e.g. a GPU option of a CPU build, an instruction set switch under native tuning) as "default". So wherever a build may not pass an option, write both its default value and "default", e.g. {"FOO_GPU": ["OFF", "default"]} for builds without the GPU backend, also when flags.json lists only ON.
- {} always holds.
- The pseudo-option "cpu_arch" ("x86" or "arm") is the CPU family of the machine the build runs on. Use it where an option's effect or default differs between x86 and Arm, e.g. {"cpu_arch": "arm"} for an x86 instruction set switch that an Arm build ignores, rather than guessing the family from compiler flags.
- The option "gpu_compiler" of the measurement harness ("clang", or "default": the build system's default CUDA compiler, nvcc) may be used where an option's effect or default depends on the GPU compiler.
- A list of settings objects, [{...}, {...}]: one of them must hold. Use it when an abstract value can come about in several ways (e.g. SIMD width "native" from a native-tuning switch or from -march=native).

Rules:
- Decide each option by what it does in the source (which code it compiles, which flags it adds, which path it selects at run time), then pick the abstract flag whose description names that mechanism. Where a description says what does not belong to it, follow that.
- The values of an abstract flag are tried in the order you write them; the first whose settings hold is the build's value, and if none holds the build has no value for that flag. Put specific values before general ones; end with {} only if every remaining build really has that value.
- One abstract flag may combine several options (e.g. two switches that force one of two kernel libraries: vendor, custom, or auto when neither is forced). One option feeds several abstract flags only if it really controls several mechanisms (e.g. a switch that both selects a precision and compiles extra kernels); do not repeat an option under similar flags.
- Numeric options (block sizes, register caps, ...): map each number by the value meanings of the description.
- requires: settings that must hold for the flag to exist in the build at all, e.g. the GPU backend switch for GPU-only options.
- unless: a list of settings under which the value cannot be known from the build options, e.g. individual instruction sets when the build tunes for the native CPU; such builds get no value.
- Compiler flags (the "compiler" and "cuda_compiler" groups of flags.json) have the same names in every application and are read directly; never map them on their own. Use them in settings only together with application options whose effect depends on them (e.g. -march, when the application's SIMD code follows the compiler target or its instruction set switches interact with it).
- Where an option's effect depends on the compiler (e.g. which LTO flag CMake's INTERPROCEDURAL_OPTIMIZATION adds, which instruction sets a target flag implies), assume the compiler that the compiler flags of flags.json belong to (clang if they include clang-only flags such as -fvectorize).
- An application option whose effect is to add a compiler flag (e.g. an option that adds -ffast-math, --use_fast_math or -fno-math-errno) maps onto that compiler flag's abstract flag in host_compiler or device_compiler (lto for -flto/IPO). Check in the source which flags it adds.
- Use only abstract flags and values of the schema. If an option fits no abstract flag, put it in "unmapped" with the reason; do not stretch an abstract flag to cover it. Options that cannot change performance (e.g. physics features that change what is computed) also go to "unmapped". An option with a single value in flags.json (e.g. a backend switch in a device group) appears in requires, or in settings together with its default value for the builds that do not pass it.
- Base everything on the source code at this commit, not on general knowledge of the application. If the source does not decide a mapping, put the option in "unmapped" rather than guess.

Example for a fictional application whose flags.json has FOO_GPU [ON, OFF], FOO_FUSED [ON, OFF] (CMake default ON), FOO_FORCE_VENDOR_BLAS [ON, OFF], FOO_FORCE_OWN_BLAS [ON, OFF] (both default OFF), FOO_NATIVE [ON, OFF] (default ON), FOO_AVX2 [ON, OFF] (default ON if FOO_NATIVE is OFF), FOO_FASTMATH [ON, OFF] (default OFF) and FOO_CHEMISTRY [ON, OFF]:
{
  "application": "foo",
  "source": "foo at commit 0123abc",
  "kernels": {
    "fused_kernels": {
      "requires": {"FOO_GPU": "ON"},
      "values": {"on": {"FOO_FUSED": ["ON", "default"]}, "off": {"FOO_FUSED": "OFF"}},
      "evidence": "CMakeLists.txt:40 option(FOO_FUSED ... ON); src/gpu/CMakeLists.txt:12 compiles the fused kernels only if set"
    },
    "math_kernel_backend": {
      "values": {"vendor": {"FOO_FORCE_VENDOR_BLAS": "ON"}, "custom": {"FOO_FORCE_OWN_BLAS": "ON"}, "auto": {}},
      "evidence": "src/blas.cpp:88 picks the vendor or own BLAS at run time unless one is forced"
    }
  },
  "simd_and_isa": {
    "app_native_tuning": {
      "values": {"on": {"FOO_NATIVE": ["ON", "default"]}, "off": {"FOO_NATIVE": "OFF"}},
      "evidence": "cmake/arch.cmake:10 adds -march=native if FOO_NATIVE"
    },
    "simd_isa_width": {
      "values": {
        "native": [{"FOO_NATIVE": ["ON", "default"]}, {"-march": "-march=native"}],
        "256bit_full": [{"FOO_AVX2": ["ON", "default"]}, {"-march": "-march=x86-64-v3"}],
        "none": {}
      },
      "evidence": "cmake/arch.cmake:14 ignores FOO_AVX2 when FOO_NATIVE is set; FOO_AVX2 defaults to ON otherwise; the kernels also use AVX2 when the compiler target has it"
    }
  },
  "host_compiler": {
    "fast_math": {
      "values": {"on": {"FOO_FASTMATH": "ON"}, "off": {"FOO_FASTMATH": ["OFF", "default"]}},
      "evidence": "CMakeLists.txt:55 adds -ffast-math to the compile options if FOO_FASTMATH"
    }
  },
  "unmapped": {"FOO_CHEMISTRY": "compiles the chemistry module, which changes what is simulated"}
}

Only produce this JSON, nothing else.
```

## Review template (all applications)

`{SCHEMA}`, `{RULES}` (the settings and rules of the template above), `{APPLICATIONS}` (per application: source, flags.json, file) and `{CHECK}` (the output of `abstract_flags_check.py`) are filled in by `abstract_flags_prompt.py --review`.

```text
You review the abstract build flag files of several HPC applications together. Each file maps one application's build options onto abstract build flags that mean the same in every application, so that a performance model trained on the other applications transfers to it. Each file was produced by a separate run that saw only its own application, so the same mechanism may have ended up under different abstract flags or values, and defaults or match order may be wrong. Make the files consistent and correct. You can read the applications' source and edit the files; you cannot run or compile the programs.

The abstract flags, with a description of each mechanism and the meaning of each value (abstract_flags_schema.json):
<schema>
{SCHEMA}
</schema>

The format and rules every file follows:
<rules>
{RULES}
</rules>

The applications, each with the source the measured builds come from, its build options (flags.json) and its current file:
{APPLICATIONS}

The check of the current files on the measured builds (abstract_flags_check.py): per application, problems and the values the builds get per abstract flag ("-": no value, "*": from the file, otherwise from generic rules on option names; "(never varies)": a single value, which carries no information), then the table abstract flag x application:
<check>
{CHECK}
</check>

Do this:
1. Mechanisms across applications. For every option of every application (mapped or unmapped), find options of the other applications with the same mechanism, judged by what they do in the source. They must map onto the same abstract flag with values of the same meaning; options with different mechanisms must not share a flag. Decide by the schema's descriptions.
2. Unmapped options. An option that another application maps for the same mechanism is mapped here too; an option left unmapped needs a reason that holds against the descriptions.
3. Defaults and match order. Check every "default" against the build system and the order of the values against the rules, first where the check output looks suspicious: a value no build gets, a flag that never varies although its option varies, many builds without a value although the option is set.
4. Edit the files in place. Keep the format, the "evidence" of every flag (update it when you change a mapping) and the "unmapped" list. Use only abstract flags and values of the schema.
5. If a mechanism shared by two or more applications fits no description, or a description admits two readings that the applications took differently, do not stretch a flag: propose a precise change of the schema's description (or a new flag) in your report.

Finally report, as a list: file, abstract flag, before -> after, the reason with file:line in the source; then the proposed schema changes.
```
