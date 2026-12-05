"""
What is specific to WarpX when reading its runs (see load.py for the rest).

Runs come from warpx/warpx_bench-profile.py (via warpx_bench-random.py):
    build.json      cmake               -> CMake options (WarpX_*, AMReX_*, ...)
                    compiler_flags      -> one option per flag group of flags.json, e.g. "-fvectorize"
                    cuda_compiler_flags -> CUDA builds (device "cuda", GPU code compiled by clang):
                                           gpu_compiler "clang" and one "cuda:<group>" option per GPU flag,
                                           as for llama.cpp and GROMACS
    benchmark.json  avg_particle_steps_per_second -> performance (particle-steps/s, higher is better)

The workload is fixed (warpx/inputs_bench_3d, 20 steps, 2^21 particles). The thread count
follows from WarpX_COMPUTE: OMP builds run with the harness' --threads, NOACC and CUDA builds with one.
"""

from .validation import (BOOL, COMMON_SCHEMA, CLANG_CUDA_FLAGS, GPU_COMPILER_SCHEMA, compiler_flag_option,
                         compiler_flags, cuda_errors, isa_errors, schema_errors, toolchain_errors, value)

APPLICATION = "warpx"  # project_name in source.yml
UNIT = "particle-steps/s"
ARCHITECTURE_OPTIONS = {"-march", "-mcpu", "-mprefer-vector-width"}

# Options whose value follows from the hardware: the GPU architecture of the machine, as for llama.cpp
# and GROMACS (the CUDA runs built for it, too); CPU builds do not pass it.
HARDWARE_DETERMINED = {
    "CMAKE_CUDA_ARCHITECTURES":
        lambda hw: str(round(hw["gpu_compute_capability"] * 10))
        if hw.get("n_gpus", 0) > 0 and hw.get("gpu_compute_capability", 0) > 0 else None,
}

# Domains of flags.json "cpu" and the CPU and CUDA entries of "device"; the GPU flags of CUDA builds are
# the clang ones of filter_warpx_performance_flags.cuda_catalog (CLANG_CUDA_FLAGS)
BOOLEAN_OPTIONS = {"WarpX_SIMD", "WarpX_FASTMATH", "WarpX_IPO", "WarpX_UNITY_BUILD", "WarpX_EB", "WarpX_QED",
                   "AMReX_FLATTEN_FOR", "AMReX_ARRAY4_64BIT_INDEX", "AMReX_MATH_ERRNO",
                   "ABLASTR_POSITION_INDEPENDENT_CODE"}
PRECISION = {"DOUBLE", "SINGLE"}
SCHEMA = {**COMMON_SCHEMA, **GPU_COMPILER_SCHEMA, **dict.fromkeys(BOOLEAN_OPTIONS, BOOL),
          "WarpX_COMPUTE": {"OMP", "NOACC", "CUDA"},
          "AMReX_GPU_MAX_THREADS": {"128", "256", "512", "1024"},
          "WarpX_PRECISION": PRECISION, "WarpX_PARTICLE_PRECISION": PRECISION}
PREFIXES = ("WarpX_", "AMReX_", "ABLASTR_")
CUDA_OPTIONS = {"CMAKE_CUDA_ARCHITECTURES", "AMReX_GPU_MAX_THREADS", "gpu_compiler", *CLANG_CUDA_FLAGS}


def omitted_values(config, hardware):
    return {}


def unavailable(config, hardware):
    compute = value(config, "WarpX_COMPUTE")
    if compute in {"OMP", "NOACC"}:
        return CUDA_OPTIONS & config.keys()
    return set()


inert = unavailable


def validation_errors(config, hardware):
    compiler = compiler_flags(APPLICATION)
    errors = schema_errors(config, {**SCHEMA, **compiler})
    if errors:
        return errors
    flags = [value(config, option) for option in compiler if value(config, option)]
    for flag in flags:
        if flag.startswith("-mprefer-vector-width"):
            errors.extend(isa_errors(hardware, (), flag))
    if value(config, "WarpX_COMPUTE") == "CUDA":
        errors.extend(cuda_errors(config, hardware, "WarpX_COMPUTE=CUDA"))
    else:
        for option in ["AMReX_GPU_MAX_THREADS", "gpu_compiler", *CLANG_CUDA_FLAGS]:
            if value(config, option):
                errors.append(f"dependencies: {option} requires WarpX_COMPUTE=CUDA")
    # -march levels need their instructions; the harness builds with clang and OpenMP for OMP
    errors.extend(toolchain_errors({**config, "extra_flags": " ".join(flags)}, hardware,
                                   openmp=value(config, "WarpX_COMPUTE") == "OMP",
                                   lto=value(config, "WarpX_IPO", "OFF").upper() in {"ON", "TRUE", "1", "YES"}))
    return list(dict.fromkeys(errors))


def valid(config, hardware):
    return not validation_errors(config, hardware)


# The CUDA runs of 2026-11 left "Accelerators" and "GPU Backends" in system.json empty (the GPU is only in
# the nvidia-smi text), so they would count as CPU runs. Their GPU is the one the build targeted: recorded
# here the way the llama.cpp and GROMACS harnesses record it, {"gpu": "CUDA device", "compute_cap":
# architecture / 10} and the backend {"Cuda": {"version": "enabled"}}.
def system_info(system, build):
    if build.get("device") != "cuda":
        return system
    accelerators = system.get("Accelerators", {}).get("Accelerators", {})
    if not (isinstance(accelerators, dict) and accelerators.get("nvidia")):
        architecture = str(build["cmake"]["CMAKE_CUDA_ARCHITECTURES"]).split(";")[0].split("-")[0]
        gpu = {"gpu": "CUDA device", "compute_cap": int(architecture) / 10}
        system = {**system, "Accelerators": {"Accelerators": {"nvidia": [gpu]}}}
    if not any(name.lower() == "cuda" for name in system.get("GPU Backends") or {}):
        system = {**system, "GPU Backends": {**(system.get("GPU Backends") or {}), "Cuda": {"version": "enabled"}}}
    return system


# extract build config from build.json
def build_config(build):
    config = {option: str(v) for option, v in build["cmake"].items()}
    for flag in build.get("compiler_flags", []):
        config[compiler_flag_option(flag)] = flag
    if build.get("device") == "cuda":   # the harness compiles CUDA code with clang++ only
        config["gpu_compiler"] = "clang"
        for flag in build.get("cuda_compiler_flags", []):
            config["cuda:" + compiler_flag_option(flag)] = flag
    return config


# extract performance from benchmark.json: one entry, mean over the timed repetitions
def performance(benchmark):
    assert len(benchmark) == 1, f"expected one benchmark entry, got {len(benchmark)}"
    return float(benchmark[0]["avg_particle_steps_per_second"])


# how to pass one option to the build
def build_argument(option, value):
    if option in compiler_flags(APPLICATION) or option in CLANG_CUDA_FLAGS:
        return value
    return f"{option}={value}" if option == "gpu_compiler" else f"-D{option}={value}"
