"""
What is specific to MILC when reading its runs (see load.py for the rest).

Runs come from milc/milc_bench-profile.py (via milc_bench-random.py), CPU builds only:
    build.json      cmake          -> CMake options (PRECISION, OMP, KS_MULTICG, INLINE_*, WANTQUDA)
                    compiler_flags -> one option per flag group of flags.json, e.g. "-fvectorize"
    benchmark.json  avg_trajectories_per_second -> performance (trajectories/s, higher is better)

The workload is fixed (ks_imp_rhmc / su3_rhmd_hisq on an 8^4 lattice, 10 MD steps, 5 repetitions).
"""

from .validation import (COMMON_SCHEMA,compiler_flag_option, compiler_flags, flag_catalog,
                         isa_errors, schema_errors, toolchain_errors, value)

APPLICATION = "milc"  # project_name in source.yml
UNIT = "trajectories/s"

# Options whose value follows from the hardware: none for the CPU builds.
HARDWARE_DETERMINED = {}

# Single precision with the FAKE multi-mass solver goes NaN (milc/README.md): blocked in flags.json,
# and the one such run that completed has unstable CG iterations, so it is left out of the data.
UNSTABLE = {"PRECISION": "1", "KS_MULTICG": "FAKE"}


def _schema():
    catalog = flag_catalog(APPLICATION)
    options = {**catalog["cpu"], **catalog["device"]["CPU"]}
    return {**COMMON_SCHEMA, **{option: set(values) for option, values in options.items()}}


def validation_errors(config, hardware):
    compiler = compiler_flags(APPLICATION)
    errors = schema_errors(config, {**_schema(), **compiler})
    if errors:
        return errors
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


# runs left out of the data entirely (see UNSTABLE)
def excluded(build):
    cmake = {option: str(v) for option, v in build.get("cmake", {}).items()}
    return all(cmake.get(option) == expected for option, expected in UNSTABLE.items())


# extract build config from build.json
def build_config(build):
    config = {option: str(v) for option, v in build["cmake"].items()}
    for flag in build.get("compiler_flags", []):
        config[compiler_flag_option(flag)] = flag
    return config


# extract performance from benchmark.json: one entry, mean over the timed repetitions
def performance(benchmark):
    assert len(benchmark) == 1, f"expected one benchmark entry, got {len(benchmark)}"
    return float(benchmark[0]["avg_trajectories_per_second"])


# how to pass one option to the build
def build_argument(option, value):
    return value if option in compiler_flags(APPLICATION) else f"-D{option}={value}"
