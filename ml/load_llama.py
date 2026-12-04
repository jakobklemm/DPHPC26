"""
What is specific to llama.cpp when reading its runs (see load.py for the rest).

Runs come from llama_gpu_bench.py (build-<run id>.json) or llama_gpu_bench-profile.py (build.json):
    cmake_definitions_in_order -> CMake options
    configure_command          -> compiler and build type (build.json only)
    compiler_flags             -> one option per flag group of flags.json, e.g. "-fvectorize" (build.json only)
    runtime_environment        -> Vulkan GGML_VK_* switches that were set
    cuda_compiler, cuda_flags  -> gpu_compiler and one "cuda:<group>" option per GPU flag (clang-CUDA builds only)
    benchmark.json             llama-bench output -> performance (tokens per second)
"""

import shlex

from .validation import (BOOL, COMMON_SCHEMA, CLANG_CUDA_FLAGS, GPU_COMPILER_SCHEMA, apple, architecture, cuda_errors,
                         enabled, generic_arm, isa_errors, require, schema_errors, toolchain_errors, value,
                         compiler_flags, compiler_flag_option)

APPLICATION = "llama.cpp"  # project_name in source.yml
UNIT = "tokens/s"

# The value CMake uses for an option when the build does not pass it, so that a build that
# does not pass GGML_LTO and a build that passes -DGGML_LTO=OFF are the same build (canonical).
# Source: CMakeLists.txt and ggml/CMakeLists.txt of llama.cpp 922f53e and 62df1815b (the same
# for these options). GGML_CUDA_GRAPHS and GGML_LLAMAFILE: ON from llama.cpp's own
# CMakeLists.txt (ggml alone has OFF). "-O": the harness adds -O3 without an -O flag
# (llama_gpu_bench-profile.py, live_llama.commands).
CMAKE_DEFAULTS = {
    "GGML_LTO": "OFF", "GGML_OPENMP": "ON", "GGML_NATIVE": "ON", "GGML_CPU": "ON",
    "GGML_CPU_REPACK": "ON", "GGML_LLAMAFILE": "ON", "GGML_CPU_KLEIDIAI": "OFF",
    "GGML_AVX_VNNI": "OFF", "GGML_AVX512": "OFF", "GGML_AVX512_VBMI": "OFF",
    "GGML_AVX512_VNNI": "OFF", "GGML_AVX512_BF16": "OFF",
    "GGML_CUDA": "OFF", "GGML_VULKAN": "OFF", "GGML_HIP": "OFF", "GGML_SYCL": "OFF",
    "GGML_CUDA_FA": "ON", "GGML_CUDA_GRAPHS": "ON", "GGML_CUDA_FORCE_MMQ": "OFF",
    "GGML_CUDA_FORCE_CUBLAS": "OFF", "GGML_CUDA_NO_VMM": "OFF", "GGML_CUDA_FA_ALL_QUANTS": "OFF",
    "GGML_CUDA_NO_PEER_COPY": "OFF", "GGML_ACCELERATE": "ON",
    "-O": "-O3",
}
# What older loaders wrote into every row; kept so that parse_run rows stay as they were
RECORDED_DEFAULTS = ("GGML_LTO", "GGML_OPENMP", "GGML_CUDA_FA")
# x86 instruction switches without GGML_NATIVE: ON unless GGML_NATIVE is ON (ggml INS_ENB)
NATIVE_DEFAULTS = ("GGML_SSE42", "GGML_AVX", "GGML_AVX2", "GGML_BMI2", "GGML_FMA", "GGML_F16C")

# Options whose value follows from the hardware, {option: rule(hardware) -> value or None if not passed}
HARDWARE_DETERMINED = {
    "CMAKE_CUDA_ARCHITECTURES":
        lambda hw: str(round(hw["gpu_compute_capability"] * 10))
        if hw.get("n_gpus", 0) > 0 and hw.get("gpu_compute_capability", 0) > 0 else None,
}


# Supported prediction profile: the repository's flags.json plus the build
# arguments emitted by the harness. Extend this schema when adding new options.
# Sources: https://github.com/ggml-org/llama.cpp/blob/master/ggml/CMakeLists.txt
# https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/CMakeLists.txt
CPU_FEATURES = {
    "GGML_SSE42": ("sse42",), "GGML_AVX": ("avx",), "GGML_AVX2": ("avx2",),
    "GGML_FMA": ("fma",), "GGML_F16C": ("f16c",), "GGML_BMI2": ("bmi2",),
    "GGML_AVX_VNNI": ("avx_vnni",),
    "GGML_AVX512": ("avx512", "avx512bw", "avx512dq", "avx512vl", "avx512cd"),
    "GGML_AVX512_VBMI": ("avx512", "avx512_vbmi"),
    "GGML_AVX512_VNNI": ("avx512", "avx512_vnni"),
    "GGML_AVX512_BF16": ("avx512", "avx512_bf16"),
}
BOOLEAN_OPTIONS = set(CPU_FEATURES) | {
    "GGML_CUDA", "GGML_NATIVE", "GGML_LTO", "GGML_CPU", "GGML_CPU_REPACK",
    "GGML_LLAMAFILE", "GGML_OPENMP", "GGML_CUDA_FORCE_MMQ", "GGML_CUDA_FORCE_CUBLAS",
    "GGML_CUDA_NO_VMM", "GGML_CUDA_FA", "GGML_CUDA_FA_ALL_QUANTS", "GGML_CUDA_GRAPHS",
    "GGML_CUDA_NO_PEER_COPY", "GGML_CUDA_F16", "GGML_HIP", "GGML_SYCL", "GGML_VULKAN",
    "GGML_METAL", "GGML_BLAS", "GGML_BACKEND_DL", "LLAMA_CURL",
    "GGML_ACCELERATE", "GGML_CPU_KLEIDIAI",
    # Vulkan switches: environment variables of the benchmark, not CMake options
    "GGML_VK_DISABLE_F16", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_FUSION",
    "GGML_VK_DISABLE_GRAPH_OPTIMIZE", "GGML_VK_DISABLE_MMVQ", "GGML_VK_FORCE_MMVQ",
    "GGML_VK_DISABLE_MULTI_ADD", "GGML_VK_DISABLE_DESCRIPTOR_REUSE", "GGML_VK_DISABLE_ASYNC",
    "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "GGML_VK_SERIALIZE_SUBMISSIONS", "GGML_VK_ALLOW_GRAPHICS_QUEUE",
}
# Compiler flags of the harness: the flag groups of flags.json "compiler", {option: check(flag)}.
# The option is the flag group, its value the flag passed, e.g. "-fvectorize": "-fno-vectorize".
# Any flag of the group is accepted, also the harness' "off" values that flags.json does not list.
# Loaded lazily by compiler_flags(APPLICATION), not when importing this module.
# Toolchain choices read from configure_command; the tuned options come from the other fields
TOOLCHAIN = {"CMAKE_BUILD_TYPE", "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER"}
SCHEMA = {**COMMON_SCHEMA, **GPU_COMPILER_SCHEMA, **dict.fromkeys(BOOLEAN_OPTIONS, BOOL),
          "GGML_BLAS_VENDOR": {"Generic", "OpenBLAS", "FLAME", "Intel10_64lp", "Apple", "All"}}


def validation_errors(config, hardware):
    compiler = compiler_flags(APPLICATION)
    errors = schema_errors(config, {**SCHEMA, **compiler})
    if errors:
        return errors
    # CUDA tuning constraints only with an active CUDA backend
    if enabled(config, "GGML_CUDA"):
        errors.extend(cuda_errors(config, hardware, "GGML_CUDA"))
        if enabled(config, "GGML_CUDA_FORCE_MMQ") and enabled(config, "GGML_CUDA_FORCE_CUBLAS"):
            errors.append("dependencies: CUDA FORCE_MMQ and FORCE_CUBLAS are mutually exclusive")
    if enabled(config, "GGML_BACKEND_DL") and not enabled(config, "BUILD_SHARED_LIBS", True):
        errors.append("dependencies: GGML_BACKEND_DL requires BUILD_SHARED_LIBS")
    # Native CPU tuning bypassing individual x86 instruction switches
    arch = str(hardware.get("cpu_arch", "unknown")).lower()
    x86 = arch in {"x86_64", "amd64", "x86", "i686"}
    if (x86 or arch == "unknown") and enabled(config, "GGML_CPU", True) and not enabled(config, "GGML_NATIVE", True):
        # Implicit x86 instruction defaults with native tuning disabled
        default_isa = {"GGML_SSE42", "GGML_AVX", "GGML_AVX2", "GGML_FMA", "GGML_F16C", "GGML_BMI2"}
        for option, features in CPU_FEATURES.items():
            if enabled(config, option, x86 and option in default_isa):
                errors.extend(isa_errors(hardware, features, option))
    for option, feature in {"GGML_HIP": "hip", "GGML_SYCL": "sycl", "GGML_VULKAN": "vulkan",
                            "GGML_METAL": "metal"}.items():
        if enabled(config, option):
            require(errors, hardware, feature, f"toolchain: {option} requires {feature} support")
    if enabled(config, "GGML_BLAS"):
        # Selected BLAS vendor → required library
        vendor = value(config, "GGML_BLAS_VENDOR", "Generic")
        feature = {"OpenBLAS": "openblas", "Intel10_64lp": "mkl", "Apple": "accelerate"}.get(vendor, "blas")
        require(errors, hardware, feature, f"toolchain: GGML_BLAS requires {vendor} BLAS")
    if enabled(config, "LLAMA_CURL"):
        require(errors, hardware, "curl", "toolchain: LLAMA_CURL requires libcurl")
    # Compiler flags checked like extra flags of the build (e.g. -march=x86-64-v3 needs AVX2)
    flags = [value(config, option) for option in compiler if value(config, option)]
    # Same experiment policy as llama_gpu_bench-profile.py, including flags
    # supplied through raw CMake compiler settings rather than flag groups.
    build_type = value(config, "CMAKE_BUILD_TYPE", "").upper()
    compiler_settings = [f"CMAKE_{language}_FLAGS{suffix}"
                         for language in ("C", "CXX", "CUDA")
                         for suffix in (("", f"_{build_type}") if build_type else ("",))]
    for option in compiler_settings:
        try:
            flags.extend(shlex.split(value(config, option, "")))
        except ValueError:
            errors.append(f"schema: malformed flags in {option}")
    for flag in flags:
        if flag in {"-O0", "-Ofast", "-ffast-math"}:
            errors.append(f"policy: {flag} is excluded by the llama benchmark runner")
    for flag in flags:
        if flag.startswith("-mprefer-vector-width"):
            errors.extend(isa_errors(hardware, (), flag))
    # The -mcpu catalog holds ARM targets only; KleidiAI is an AArch64 library (ggml-cpu: FATAL_ERROR elsewhere)
    if value(config, "-mcpu"):
        errors.extend(isa_errors(hardware, (), value(config, "-mcpu"), "arm"))
    if enabled(config, "GGML_CPU_KLEIDIAI"):
        errors.extend(isa_errors(hardware, (), "GGML_CPU_KLEIDIAI", "arm"))
    errors.extend(toolchain_errors({**config, "extra_flags": " ".join(flags)}, hardware,
                                   openmp=enabled(config, "GGML_OPENMP", True),
                                   lto=enabled(config, "GGML_LTO")))
    return list(dict.fromkeys(errors))


def valid(config, hardware):
    return not validation_errors(config, hardware)


# --- One name per build (load.canonical) -------------------------------------------
# Options that only exist with a backend, and options whose values only make sense on one
# CPU family (the search space takes their values from builds on the same family).
CUDA_OPTIONS = ("GGML_CUDA_", "CMAKE_CUDA_", "gpu_compiler", "cuda:")
VULKAN_OPTIONS = ("GGML_VK_", "GGML_VULKAN_")
ARCHITECTURE_OPTIONS = {*CPU_FEATURES, "-march", "-mprefer-vector-width", "-mcpu", "GGML_CPU_KLEIDIAI"}


def omitted_values(config, hardware):
    """{option: value CMake (or the compiler) uses} for options this build does not pass."""
    defaults = {**CMAKE_DEFAULTS, "GGML_METAL": "ON" if apple(hardware) else "OFF",
                "GGML_BLAS": "ON" if apple(hardware) else "OFF"}
    if generic_arm(hardware):
        defaults["-mcpu"] = "-mcpu=generic"
    native = enabled(config, "GGML_NATIVE", defaults["GGML_NATIVE"] == "ON")
    defaults.update(dict.fromkeys(NATIVE_DEFAULTS, "OFF" if native else "ON"))
    return defaults


def unavailable(config, hardware):
    """Options without effect because of the machine or the backend: the same for every build of a session."""
    def options(prefixes):
        return {option for option in config if option.startswith(prefixes)}

    result = set()
    if not enabled(config, "GGML_CUDA"):
        result |= options(CUDA_OPTIONS)
    elif value(config, "gpu_compiler", "nvcc") != "clang":
        result |= set(CLANG_CUDA_FLAGS) & set(config)   # nvcc builds take no clang GPU flags
    if not enabled(config, "GGML_VULKAN"):
        result |= options(VULKAN_OPTIONS)
    family = architecture(hardware)
    if family not in (None, "x86"):
        result |= set(CPU_FEATURES) & set(config)       # ggml-cpu reads them in its x86 branch only
    if family not in (None, "arm") and not enabled(config, "GGML_CPU_KLEIDIAI"):
        result.add("GGML_CPU_KLEIDIAI")                 # OFF elsewhere; ON is invalid there (validation)
    if not apple(hardware):
        result.add("GGML_ACCELERATE")                   # ggml-cpu: if (APPLE AND GGML_ACCELERATE)
    return result & set(config)


def inert(config, hardware):
    """Options of this build that change nothing, so passing them or not is the same build."""
    result = unavailable(config, hardware)
    if enabled(config, "GGML_NATIVE", True):
        result |= set(CPU_FEATURES) & set(config)       # -march=native replaces the instruction switches
    return result


# extract build config from build-<run>.json or build.json
def build_config(build):
    config = {option: CMAKE_DEFAULTS[option] for option in RECORDED_DEFAULTS}
    for flag in build["cmake_definitions_in_order"]:
        name, _, value = flag[len("-D"):].partition("=")
        config[name] = value.strip('"')
    for argument in build.get("configure_command", []):
        name, _, value = argument.removeprefix("-D").partition("=")
        if argument.startswith("-D") and name in TOOLCHAIN:
            config[name] = value
    for flag in build.get("compiler_flags", []):
        config[compiler_flag_option(flag)] = flag
    # Vulkan switches: a variable that is set is ON whatever its value, see
    # llama_gpu_bench-profile.py. Switches that are not set keep their default.
    for name in build.get("runtime_environment", {}):
        config[name] = "ON"
    # clang-CUDA builds (--cuda-compiler clang): GPU flags as "cuda:<group>" options,
    # like GROMACS. nvcc builds record neither field and keep the defaults.
    if build.get("cuda_compiler", "nvcc") != "nvcc":
        config["gpu_compiler"] = build["cuda_compiler"]
        for flag in build.get("cuda_flags", []):
            config["cuda:" + compiler_flag_option(flag)] = flag
    return config


# extract performance metrics from benchmark.json
def performance(benchmark):
    """
    benchmark.json holds one entry per test, currently for llama two:
      - prompt processing (n_prompt=512): reads a prompt, compute-bound
      - token generation  (n_gen=128):    writes an answer, memory-bound
    """
    # The tests are combined into the total time for the whole benchmark
    # workload (here: read 512 tokens, then generate 128). Each test thus
    # counts as much as the time it takes: on GB10 generation takes ~1.27 s and
    # prompt processing ~0.09 s, so generation is ~93 % of the time and effects
    # on prompt processing alone (e.g. FORCE_CUBLAS, -28 % there) barely show.
    total_seconds = sum(test["avg_ns"] for test in benchmark) / 1e9
    total_tokens = sum(test["n_prompt"] + test["n_gen"] for test in benchmark)
    # Returned as tokens per second over the whole workload, so that higher is
    # better like for the other applications.
    return total_tokens / total_seconds


# how to pass one option to the build: compiler flags as they are, the rest as CMake definitions
def build_argument(option, value):
    if option in compiler_flags(APPLICATION) or option in CLANG_CUDA_FLAGS:
        return value
    return f"{option}={value}" if option == "gpu_compiler" else f"-D{option}={value}"
