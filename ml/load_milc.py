"""
What is specific to MILC when reading its runs (see load.py for the rest).

Runs come from the MILC CPU and QUDA campaign harnesses:
    build.json      cmake, compiler_flags, quda_options, cuda_flags -> build configuration
    benchmark.json  avg_trajectories_per_second -> performance (trajectories/s, higher is better)
"""

from .validation import (CLANG_CUDA_FLAGS, COMMON_SCHEMA, compiler_flag_option, compiler_flags, cuda_errors, flag_catalog,
                         isa_errors, schema_errors, toolchain_errors, value)

APPLICATION = "milc"  # project_name in source.yml
UNIT = "trajectories/s"

ARCHITECTURE_OPTIONS = {"-march", "-mcpu", "-mprefer-vector-width", "INLINE_SSE", "INLINE_SSE_GLOBAL"}


def quda_arch(hardware):
    capability = hardware.get("gpu_compute_capability", 0)
    return f"sm_{round(capability * 10)}" if capability > 0 else None


HARDWARE_DETERMINED = {"QUDA_GPU_ARCH": quda_arch}

# Single precision with the FAKE multi-mass solver goes NaN (milc/README.md): blocked in flags.json,
# and the one such run that completed has unstable CG iterations, so it is left out of the data.
UNSTABLE = {"PRECISION": "1", "KS_MULTICG": "FAKE"}


def cuda_options():
    catalog = flag_catalog(APPLICATION)
    # GPU architecture belongs to QUDA; the generic catalog also lists it under the device.
    device = {name: values for name, values in catalog["device"]["CUDA"].items()
              if not name.startswith("QUDA_") and name != "WANTQUDA"}
    return {**device, **catalog["quda"], "QUDA_GPU_ARCH": None, **cuda_flag_groups()}


def cuda_flag_groups():
    catalog = flag_catalog(APPLICATION)["cuda_compiler"]
    return {**CLANG_CUDA_FLAGS, **{f"cuda:{name.removeprefix('cuda:')}": values for name, values in catalog.items()}}


def _schema():
    catalog = flag_catalog(APPLICATION)
    options = {**catalog["cpu"], **cuda_options(), "WANTQUDA": ("ON", "OFF")}
    options["QUDA_GPU_ARCH"] = lambda arch: arch.startswith("sm_") and arch[3:].isdecimal()
    options["gpu_compiler"] = ("clang",)
    return {**COMMON_SCHEMA, **{option: values if callable(values) else set(values)
                               for option, values in options.items()}}


def validation_errors(config, hardware):
    compiler = compiler_flags(APPLICATION)
    errors = schema_errors(config, {**_schema(), **compiler})
    if errors:
        return errors
    if value(config, "WANTQUDA") == "ON":
        errors.extend(cuda_errors(config, hardware, "WANTQUDA=ON"))
        if (target := quda_arch(hardware)) and value(config, "QUDA_GPU_ARCH", target) != target:
            errors.append(f"hardware: this QUDA build requires {target}")
    elif any(value(config, name) is not None for name in (*cuda_options(), "gpu_compiler")):
        errors.append("dependencies: QUDA and CUDA options require WANTQUDA=ON")
    flags = [value(config, option) for option in compiler if value(config, option)]
    for flag in flags:
        if flag.startswith("-mprefer-vector-width"):
            errors.extend(isa_errors(hardware, (), flag))
    lto = value(config, "-flto", "-fno-lto") != "-fno-lto"
    # -march levels need their instructions; the harness builds with clang
    errors.extend(toolchain_errors({**config, "extra_flags": " ".join(f for f in flags if not f.startswith("-flto"))},
                                   hardware, openmp=value(config, "OMP", "ON").upper() in {"ON", "TRUE", "1", "YES"},
                                   lto=lto))
    return list(dict.fromkeys(errors))


def valid(config, hardware):
    return not validation_errors(config, hardware)


def omitted_values(config, hardware):
    return {}


def unavailable(config, hardware):
    if value(config, "WANTQUDA") == "ON":
        return set()
    return (cuda_options().keys() | {"gpu_compiler"}) & config.keys()


inert = unavailable


# runs left out of the data entirely (see UNSTABLE)
def excluded(build):
    cmake = {option: str(v) for option, v in build.get("cmake", {}).items()}
    return all(cmake.get(option) == expected for option, expected in UNSTABLE.items())


# extract build config from build.json
def build_config(build):
    config = {option: str(v) for option, v in build["cmake"].items()}
    for flag in build.get("compiler_flags", []):
        config[compiler_flag_option(flag)] = flag
    if build.get("device") == "cuda":
        config.update({option: str(v) for option, v in build.get("quda_options", {}).items()})
        config["gpu_compiler"] = "clang"
        groups = {flag: name for name, flags in cuda_flag_groups().items() for flag in flags}
        for flag in build.get("cuda_flags", []):
            config[groups.get(flag, "cuda:" + compiler_flag_option(flag))] = flag
    return config


def workload_label(device, lattice, steps):
    return f"{device.lower()}:{lattice}:{steps}"


def benchmark_workload(benchmark, build):
    result = benchmark[0]
    device = result.get("backends") or build.get("device")
    if device and result.get("lattice") and result.get("steps"):
        return workload_label(device, result["lattice"], result["steps"])
    return ""


# extract performance from benchmark.json: one entry, mean over the timed repetitions
def performance(benchmark):
    assert len(benchmark) == 1, f"expected one benchmark entry, got {len(benchmark)}"
    return float(benchmark[0]["avg_trajectories_per_second"])


# how to pass one option to the build
def build_argument(option, value):
    if option in compiler_flags(APPLICATION) or option.startswith("cuda:"):
        return value
    return f"{option}={value}" if option == "gpu_compiler" else f"-D{option}={value}"
