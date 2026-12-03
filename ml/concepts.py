"""Shared meaning of application build options, for transfer across applications (ml/transfer.py).

Every application names its build options differently (GGML_LTO, WarpX_IPO, -flto), but many mean the
same: link-time optimization, floating point precision, OpenMP, fused kernels, ... These meanings are the
abstract flags of properties/abstract_flags/abstract_flags_schema.json; concepts(config) gives the abstract flags of one
build, so that the pretrained model of --transfer application learns their effect on the known
applications and applies it to the target, also to an application that is not known yet.

Two sources, both giving "concept:<abstract flag>" with the schema's values:

1. The application's abstract flag file (properties/<model>/abstract_flags/<application>.json, generated
   by the prompt of properties/abstract_flags/ABSTRACT_FLAGS_PROMPT.md): for every abstract flag, which concrete
   settings give which value, e.g.
       "fused_kernels": {"requires": {"GGML_CUDA": "ON"},
                         "values": {"on": {"GGML_CUDA_FA": ["ON", "default"]}, "off": {"GGML_CUDA_FA": "OFF"}}}
   A value holds when all its settings hold (a list: one of them; "default": the option was not passed),
   or one of several such sets (a list of sets); the first value that holds is the flag's value, none:
   no value. "requires" (all hold) and "unless" (a list of sets, none holds) decide whether the flag
   applies to the build at all. Settings may also name the pseudo-option cpu_arch ("x86", "arm"),
   the CPU family of the machine. Options the file lists as "unmapped" get no value (no rule either).
   Application options that add a compiler flag map onto the abstract flag
   of that compiler flag (e.g. an option adding -ffast-math: fast_math), next to the rules below.

2. Generic rules on option names and values (no application names), for options the file does not
   mention and applications without a file. TAIL: the option name without its project prefix and
   ENABLE_/USE_/WITH_, e.g. GMX_DOUBLE -> DOUBLE, FOO_ENABLE_LTO -> LTO, OMP -> OMP:
    floating_point_precision  TAIL PRECISION (SINGLE/FLOAT/1/SP -> fp32, DOUBLE/2/DP -> fp64, MIXED ->
                              mixed) or DOUBLE (ON -> fp64, OFF -> fp32)
    lto                       TAIL LTO, IPO or INTERPROCEDURAL_OPTIMIZATION (ON -> full, OFF -> off),
                              compiler flag -flto (-flto=thin -> thin, -flto/-flto=full -> full)
    cpu_multithreading        TAIL OPENMP or OMP (ON -> openmp, OFF -> internal_pool), or a
                              COMPUTE/BACKEND option set to OMP (openmp) or NOACC/SERIAL/NONE
                              (single_thread)
    hand_tuned_simd_kernels   options naming SIMD (decisive: off if one is off, e.g. GMX_SIMD=None,
                              GMX_USE_SIMD_KERNELS=OFF), otherwise instruction set switches
                              SSE*/AVX*/NEON/SVE* (on if one is on)
    shared_linking            TAIL SHARED_LIBS (BUILD_SHARED_LIBS)
    fast_math                 TAIL containing FASTMATH/FAST_MATH (ON/OFF) of a host option, compiler flag
                              -ffast-math
    device_fast_math          the same for an option naming CUDA/HIP/GPU/DEVICE/SYCL, compiler flag
                              --use_fast_math
    math_errno                TAIL MATH_ERRNO (ON/OFF), compiler flag -fmath-errno
    device_opt_level          GPU compiler optimization level: clang cuda:-O or nvcc -Xptxas -O (O1-O3)
   Values that say nothing ("default": the option was not passed) give no value.
"""

import json
import re
from pathlib import Path

from .validation import architecture

CONCEPT = "concept:"

TRUE = {"ON", "TRUE", "YES", "1"}
FALSE = {"OFF", "FALSE", "NO", "0", "NONE"}
ISA = re.compile(r"^(SSE\w*|SSSE3|AVX\w*|NEON\w*|SVE\w*)$")


def switch(value):
    """ON/OFF-like value -> "on"/"off", None for anything else."""
    value = str(value).upper()
    return "on" if value in TRUE else "off" if value in FALSE else None


def tail(name):
    """Option name without its project prefix and ENABLE_/USE_/WITH_: GMX_DOUBLE -> DOUBLE,
    FOO_ENABLE_LTO -> LTO, PRECISION -> PRECISION."""
    name = name.upper().split("_", 1)[1] if "_" in name else name.upper()
    return re.sub(r"^(ENABLE|USE|WITH)_", "", name)


def floating_point_precision(name, value):
    value = str(value).upper()
    if tail(name) == "PRECISION":
        if value in {"SINGLE", "FLOAT", "1", "SP"}:
            return "fp32"
        if value in {"DOUBLE", "2", "DP"}:
            return "fp64"
        return "mixed" if value == "MIXED" else None
    if tail(name) == "DOUBLE":
        return {"on": "fp64", "off": "fp32"}.get(switch(value))
    return None


def lto(name, value):
    if name == "-flto":
        value = str(value)
        return "off" if value == "-fno-lto" else "thin" if value == "-flto=thin" else (
            "full" if value in {"-flto", "-flto=full"} else None)
    if tail(name) in {"LTO", "IPO", "INTERPROCEDURAL_OPTIMIZATION"}:
        return {"on": "full", "off": "off"}.get(switch(value))
    return None


def cpu_multithreading(name, value):
    if tail(name) in {"OPENMP", "OMP"}:
        return {"on": "openmp", "off": "internal_pool"}.get(switch(value))
    if tail(name) in {"COMPUTE", "BACKEND"}:
        value = str(value).upper()
        return "openmp" if value in {"OMP", "OPENMP"} else (
            "single_thread" if value in {"NOACC", "SERIAL", "NONE"} else None)
    return None


def shared_linking(name, value):
    return switch(value) if tail(name) == "SHARED_LIBS" else None


DEVICE = re.compile(r"CUDA|HIP|GPU|DEVICE|SYCL")


def fast_math(name, value):
    if name == "-ffast-math":
        return "on" if value == "-ffast-math" else "off" if value == "-fno-fast-math" else None
    return switch(value) if re.search(r"FAST_?MATH", tail(name)) and not DEVICE.search(name.upper()) else None


def device_fast_math(name, value):
    if name in {"--use_fast_math", "cuda:-ffast-math"}:
        return "on" if value in {"--use_fast_math", "-ffast-math"} else "off" if value == "-fno-fast-math" else None
    return switch(value) if re.search(r"FAST_?MATH", tail(name)) and DEVICE.search(name.upper()) else None


def math_errno(name, value):
    if name == "-fmath-errno":
        return "on" if value == "-fmath-errno" else "off" if value == "-fno-math-errno" else None
    return switch(value) if tail(name) == "MATH_ERRNO" else None


def device_opt_level(name, value):
    if name in {"cuda:-O", "-Xptxas -O"}:
        level = re.search(r"-O(\d)$", str(value))
        return f"O{level.group(1)}" if level else None
    return None


def hand_tuned_simd_kernels(config):
    """Explicit SIMD switches decide; otherwise instruction set switches (on if one is on)."""
    explicit = [("off" if str(value).upper() in FALSE else "on")
                for name, value in config.items()
                if not name.startswith("-") and "SIMD" in name.upper() and str(value) != "default"
                and "ACCURACY" not in name.upper()]
    if explicit:
        return "off" if "off" in explicit else "on"
    switches = [switch(value) for name, value in config.items()
                if not name.startswith("-") and ISA.match(tail(name))]
    switches = [value for value in switches if value]
    if switches:
        return "on" if "on" in switches else "off"
    return None


# Rules with one value per option
PER_OPTION = {"floating_point_precision": floating_point_precision, "lto": lto,
              "cpu_multithreading": cpu_multithreading, "shared_linking": shared_linking,
              "fast_math": fast_math, "device_fast_math": device_fast_math, "math_errno": math_errno,
              "device_opt_level": device_opt_level}
# Several options of one abstract flag: the first of these values that occurs, else the first by name
PRIORITY = ["on", "full", "thin", "openmp", "fp64", "mixed"]


def resolve(values):
    preferred = [value for value in PRIORITY if value in values]
    return preferred[0] if preferred else sorted(values)[0]


# Abstract flag files

def read_schema(path):
    """{abstract flag: [values]} of properties/abstract_flags/abstract_flags_schema.json (over all its categories); a flag
    is {"description": ..., "values": {value: meaning}} or just a list of values."""
    data = json.loads(Path(path).read_text())
    return {name: list(flag["values"] if isinstance(flag, dict) else flag)
            for category in data["categories"].values() for name, flag in category.items()}


def holds(config, settings):
    """settings: {option: value or [values]}, or a list of such sets (one of them holds)."""
    if isinstance(settings, list):
        return any(holds(config, one) for one in settings)
    return all(str(config.get(option, "default")) in ([str(v) for v in wanted] if isinstance(wanted, list)
                                                     else [str(wanted)])
               for option, wanted in settings.items())


def abstract_entries(data):
    """{abstract flag: {"values": ..., "requires"?, "unless"?}} of an abstract flag file: every entry
    with "values", in any grouping (device/CUDA, cpu, ...)."""
    found = {}
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict) and isinstance(value.get("values"), dict):
                found[key] = value
            elif isinstance(value, dict):
                found.update(abstract_entries(value))
    return found


def settings_options(settings):
    if isinstance(settings, list):
        return {option for one in settings for option in settings_options(one)}
    return set(settings)


CPU_ARCH = "cpu_arch"  # pseudo-option of the settings: CPU family of the machine (ml.validation.architecture)


def read_abstract_flags(path, schema=None):
    """One application file, checked against the schema ({flag: [values]}): {"flags": {abstract flag:
    entry}, "unmapped": {option: reason}} (options the file decided to leave out)."""
    path = Path(path)
    data = json.loads(path.read_text())
    entries = abstract_entries(data)
    if not entries:
        raise ValueError(f"{path}: no abstract flags (entries with \"values\")")
    for name, entry in entries.items():
        if schema is not None and name not in schema:
            raise ValueError(f"{path}: {name} is not an abstract flag of the schema")
        for value, settings in entry["values"].items():
            if schema is not None and value not in schema[name]:
                raise ValueError(f"{path}: {name}: value {value!r} not in the schema {schema[name]}")
            if not isinstance(settings, (dict, list)):
                raise ValueError(f"{path}: {name}: {value}: expected {{option: value}} or a list of them")
    unmapped = data.get("unmapped", {})
    return {"flags": entries, "unmapped": dict(unmapped) if isinstance(unmapped, dict) else {}}


def abstract_options(abstract):
    """Options an abstract flag file decides (mapped or unmapped): the rules leave them to it."""
    options = {option for entry in abstract.get("flags", {}).values() for settings in entry["values"].values()
               for option in settings_options(settings)}
    return (options | set(abstract.get("unmapped", {}))) - {CPU_ARCH}


def abstract_values(config, abstract):
    """{abstract flag: value} of one build."""
    found = {}
    for name, entry in abstract.get("flags", {}).items():
        if not holds(config, entry.get("requires", {})):
            continue
        if entry.get("unless") and holds(config, entry["unless"]):
            continue
        for value, settings in entry["values"].items():
            if holds(config, settings):
                found[name] = value
                break
    return found


def concepts(config, abstract=None, hardware=None):
    """{"concept:<abstract flag>": value} of one build ({option: value}); flags without a value are
    left out.

    abstract: the application's abstract flag file (read_abstract_flags), None/{}: rules only.
    hardware: {feature: value} of the machine (hw.* without the prefix); its CPU family is the
    pseudo-option cpu_arch ("x86", "arm", ...) of the file's settings.
    """
    abstract = abstract or {}
    covered = abstract_options(abstract)
    # The rules: options the abstract flag file does not decide
    plain = {name: value for name, value in config.items() if name not in covered}
    found = {}
    for concept, rule in PER_OPTION.items():
        values = {rule(name, value) for name, value in plain.items()} - {None}
        if values:
            found[concept] = values
    value = hand_tuned_simd_kernels(plain)
    if value:
        found["hand_tuned_simd_kernels"] = {value}
    if abstract:
        arch = architecture(hardware or {})
        settings = {**config, CPU_ARCH: arch} if arch else config
        for name, value in abstract_values(settings, abstract).items():
            found.setdefault(name, set()).add(value)
    return {CONCEPT + concept: resolve(values) for concept, values in found.items()}
