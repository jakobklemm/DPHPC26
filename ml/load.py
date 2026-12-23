"""
Step 1: read the benchmark runs of all applications into a dataframe.

The benchmarking scripts write one folder per build. The folders can be given
as they are or still zipped. Zips are read in place, also when they contain
many runs (e.g. gromacs_xaas_<date>.zip: xaas/<machine>/<run>/...).
Only four small files of each folder are used:
    source.yml           project_name      -> which application
    system.json          XaaS system discovery of the machine -> hardware features
    build-<run id>.json  build configuration
    benchmark.json       benchmark output  -> performance

What is application specific (how to read the build configuration and the
performance, options that depend on the hardware) lives in one module per
application: load_llama.py, load_gromacs.py, load_warpx.py, load_milc.py. To add an application, write such
a module and add it to APPS below.

The result is a table with one row per distinct build and platform:
    application | platform | cfg.<option>... | run_id | performance | hw.<feature>... | runs | relative
Runs of the same build on the same platform are merged into one row (see `load_table`),
their differences are pure noise, and we want each build to have the same weight
"""

import json
import re
import zipfile
from pathlib import Path

import pandas as pd
import numpy as np

from . import load_gromacs, load_llama, load_milc, load_warpx
from .validation import (COMMON_SCHEMA, architecture, catalog_errors, discovery_features, flag_catalog,
                         schema_errors, toolchain_errors)

HW = "hw."
CFG = "cfg."
DEFAULT = "default"

# project_name in source.yml -> module that knows how to read that application
APPS = {app.APPLICATION: app for app in [load_llama, load_gromacs, load_warpx, load_milc]}

# Resolve default data folders relative to the repository, not the working directory.
REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = {
    "llama.cpp": REPOSITORY_ROOT / "llama" / "results",
    "gromacs": REPOSITORY_ROOT / "gromacs" / "results",
    "warpx": REPOSITORY_ROOT / "warpx" / "results",
    "milc": REPOSITORY_ROOT / "milc" / "results",
}

# Options whose value follows from the hardware, as {option: rule(hardware) -> value}, learning them would not work.
# A rule returning None means the option is not passed.
HARDWARE_DETERMINED = {
    option: (lambda hw, rule=rule: rule(hw) or DEFAULT)
    for app in APPS.values() for option, rule in app.HARDWARE_DETERMINED.items()
}


# Can a configuration be built and run on this hardware? Excludes e.g. GMX_SIMD=AVX_512 on an ARM CPU.
# Models pass their application; direct callers can infer it from option names.
def validation_errors(config, hardware, app=None):
    # Omitted cross-application columns excluded from validation
    config = {k: v for k, v in config.items() if v != DEFAULT}
    if app is None:
        applications = set()
        for option in config:
            if option.startswith(("GGML_", "LLAMA_")):
                applications.add("llama.cpp")
            elif option.startswith("GMX_") or option in load_gromacs.HARNESS_OPTIONS:
                applications.add("gromacs")
            elif option.startswith(load_warpx.PREFIXES):
                applications.add("warpx")
        if len(applications) > 1:
            return ["schema: configuration mixes options from different applications"]
        app = next(iter(applications), None)
    if app is None:
        # Shared CMake checks for configurations without application-specific options
        return schema_errors(config, COMMON_SCHEMA) + toolchain_errors(config, hardware)
    if app not in APPS:
        return [f"schema: unsupported application {app}"]
    return (APPS[app].validation_errors(config, hardware)
            + catalog_errors(config, app, getattr(APPS[app], "CMAKE_DEFAULTS", {})))


def valid(config, hardware, app=None):
    return not validation_errors(config, hardware, app)


# --- One name per build ------------------------------------------------------------
# DEFAULT ("not passed") hides two cases: CMake then uses its own value, so a build without
# -DGGML_CUDA_GRAPHS and one with -DGGML_CUDA_GRAPHS=ON are the same build; or the option has
# no effect at all (CUDA options of a CPU build), so every value of it is the same build.
# canonical() writes every build the same way: omitted options get the value CMake uses,
# options without effect are DEFAULT. Applications without these rules keep their configs.

def canonical(app, config, hardware):
    module = APPS.get(app)
    if not hasattr(module, "inert"):
        return dict(config)
    defaults = module.omitted_values(config, hardware)
    config = {option: defaults.get(option, value) if value == DEFAULT else value
              for option, value in config.items()}
    for option in module.inert(config, hardware):
        config[option] = DEFAULT
    return config


def unavailable(app, config, hardware):
    """Options without effect on this machine with this backend, for any build."""
    module = APPS.get(app)
    return module.unavailable(config, hardware) if hasattr(module, "unavailable") else set()


def inert(app, config, hardware):
    """Options without effect in this build."""
    module = APPS.get(app)
    return module.inert(config, hardware) if hasattr(module, "inert") else set()


def _hardware(row):
    return {strip(column): value for column, value in row.items() if column.startswith(HW)}


def sampling_values(table, hardware=None):
    """{option: values} of one application's table: what builds that the option affects used.

    DEFAULT is a value only where a build left the option out although it mattered (e.g. -mcpu
    on an ARM machine: the compiler's own target). Values of architecture-specific options come
    from machines of the same CPU family as `hardware` (all machines when it is unknown).
    """
    table = app_options(table)
    app = table["application"].iloc[0]
    options = [strip(c) for c in columns(table, CFG)]
    family = architecture(hardware or {})
    specific = getattr(APPS.get(app), "ARCHITECTURE_OPTIONS", set())
    values = {option: set() for option in options}
    for _, row in table.iterrows():
        row_hardware = _hardware(row)
        config = {option: row[CFG + option] for option in options}
        same_family = family is None or architecture(row_hardware) in (None, family)
        skip = inert(app, config, row_hardware)
        for option, value in config.items():
            if option not in skip and (same_family or option not in specific):
                values[option].add(value)
    return {option: sorted(found) for option, found in values.items() if found}


# files to analyze
RUN_FILES = ["source.yml", "system.json", "build.json", "benchmark.json"]
EVALUATION_ONLY = "evaluation-only"


# --- Finding runs ----------------------------------------------------------------

# on the path get all the 4 files per run
# each run is a dict {"source.yml": text, "system.json": text, "build.json": text, "benchmark.json": text}
# is a generator! hands out one run at a time
def read_runs(paths):
    for source in paths:
        path = Path(source)
        if path.suffix == ".zip":
            yield from _runs_in_zip(path)
        else:
            # Extracted run folders and zipped ones can sit side by side.
            yield from _runs_in_folder(path)
            for zip_path in sorted(path.rglob("*.zip")):
                yield from _runs_in_zip(zip_path)


# we found a folder with a run and build the dict
def _runs_in_folder(folder):
    for system in sorted(folder.rglob("system.json")):
        run = system.parent
        if (run / EVALUATION_ONLY).is_file():
            continue
        builds = list(run.glob("build-*.json"))
        files = {
            "source.yml": run / "source.yml",
            "system.json": system,
            "build.json": builds[0] if builds else run / "build.json",
            "benchmark.json": run / "benchmark.json",
        }
        if all(f.is_file() for f in files.values()):
            rel = run.relative_to(folder)
            if len(rel.parts) >= 2:
                run_path = rel.as_posix()
            elif rel == Path("."):
                resolved = run.resolve()
                run_path = f"{resolved.parent.name}/{resolved.name}"
            else:
                run_path = f"{folder.name}/{rel.as_posix()}"
            yield {**{name: f.read_text() for name, f in files.items()}, "_path": run_path}


# we found a zip with a run and build the dict
def _runs_in_zip(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        for system in sorted(n for n in names if n.endswith("system.json")):
            prefix = system[: -len("system.json")]
            # Files directly in the run folder, not in its subfolders.
            top_level = {n[len(prefix):]: n for n in names
                         if n.startswith(prefix) and "/" not in n[len(prefix):]}
            if EVALUATION_ONLY in top_level:
                continue
            top_level["build.json"] = next(
                (n for name, n in top_level.items() if re.fullmatch(r"build-.*\.json", name)),
                top_level.get("build.json"))
            if all(top_level.get(name) for name in RUN_FILES):
                run_path = f"{path.name}/{prefix.rstrip('/')}" if prefix else path.name
                yield {**{name: z.read(top_level[name]).decode() for name in RUN_FILES}, "_path": run_path}


# --- Turning one run into one row ------------------------------------------------

# extract name of the application from source.yml
def application(source_yml):
    return re.search(r"^project_name:\s*(\S+)", source_yml, re.MULTILINE).group(1)


# GPUs by vendor, {"nvidia": [...]}; some machines report a list of messages instead
def _accelerators(system):
    accelerators = system.get("Accelerators", {}).get("Accelerators", {})
    return accelerators if isinstance(accelerators, dict) else {}

# extract hardware features from system.json
def hardware_features(system):
    cpu = system.get("CPU Info", {})
    flags = cpu.get("Flags", cpu.get("Supported Vectorizations", []))
    vectorization = set(flags.split() if isinstance(flags, str) else flags)
    cpu_features_known = "Flags" in cpu or "Supported Vectorizations" in cpu
    model_name = cpu.get("Model Name", "")
    nvidia_gpus = _accelerators(system).get("nvidia", [])
    # Any spelling: discovery writes "CUDA" (ml/system.py), the measurement scripts "Cuda" (device.capitalize())
    backends = {name.lower(): record for name, record in (system.get("GPU Backends") or {}).items()}

    def backend_available(name):
        name = name.lower()
        return bool(backends[name].get("version")) if name in backends else "unknown"

    return {
        **discovery_features(system),
        "cpu_arch": cpu.get("Architecture", "unknown"),
        "cpu_vendor": ("AMD" if "AMD" in model_name else "Intel" if "Intel" in model_name
                       else "Apple" if "Apple" in model_name else "other"),
        "avx2": "avx2" in vectorization if cpu_features_known else "unknown",
        "avx512": ("avx512f" in vectorization or "avx512" in vectorization) if cpu_features_known else "unknown",
        "sve": "sve" in vectorization if cpu_features_known else "unknown",
        "neon": ("neon" in vectorization or "asimd" in vectorization) if cpu_features_known else "unknown",
        "n_gpus": len(nvidia_gpus) if "Accelerators" in system else -1,
        "gpu_vendor": "nvidia" if nvidia_gpus else "none",
        "gpu_compute_capability": float(nvidia_gpus[0]["compute_cap"]) if nvidia_gpus else 0.0,
        "cuda": backend_available("CUDA"),
        "hip": backend_available("HIP"),
        "sycl": backend_available("SYCL"),
    }

# The platform of a run or live machine: "<CPU>" or "<CPU> + <GPU>". The transfer approaches select their
# history by it (ml/transfer.py), so a live machine must get the name of its own measurements.
def platform_name(system):
    cpu = system.get("CPU Info", {}).get("Model Name", "unknown CPU")
    gpus = ["CUDA device" for _ in _accelerators(system).get("nvidia", [])]
    if not gpus and "Vulkan" in (system.get("GPU Backends") or {}):
        gpus = ["Vulkan device"]
    return " + ".join([cpu] + gpus)


def _run_labels(files, row):
    labels = [row["platform"]]
    if files.get("_path"):
        labels.append(files["_path"])
    if row["application"] == "llama.cpp":
        benchmark = json.loads(files["benchmark.json"])
        if isinstance(benchmark, list):
            for entry in benchmark:
                if isinstance(entry, dict) and entry.get("gpu_info"):
                    labels.append(str(entry["gpu_info"]))
    return labels


# compute one row of the dataframe
def parse_run(files, app=None):
    selected = application(files["source.yml"])
    if app is not None and selected != app:
        return None
    system = json.loads(files["system.json"])
    build = json.loads(files["build.json"])
    app = selected
    if app not in APPS:
        print(f"skipping run {build.get('run_id', '?')}: no loader for application {app!r}")
        return None
    if getattr(APPS[app], "excluded", lambda build: False)(build):
        return None
    # an application may complete what its harness left out of system.json (load_warpx.system_info)
    system = getattr(APPS[app], "system_info", lambda system, build: system)(system, build)
    benchmark = json.loads(files["benchmark.json"])
    row = {
        "run_id": build.get("run_id", ""),
        "application": app,
        "platform": platform_name(system),
        "performance": APPS[app].performance(benchmark),
    }
    if app == "llama.cpp":
        # Preserve the exact phase list, including duplicate or combined phases.
        row["workload"] = json.dumps(sorted(
            (test["n_prompt"], test["n_gen"]) for test in benchmark))
    elif app == "milc":
        row["workload"] = load_milc.benchmark_workload(benchmark, build)
    row.update({HW + k: v for k, v in hardware_features(system).items()})
    row.update({CFG + k: v for k, v in APPS[app].build_config(build).items()})
    return row


# --- The table -------------------------------------------------------------------

# reads all runs (optionally only of one application) into a dataframe
def load_table(paths=None, app=None, *, skip_invalid_json=False, prompt=512, generate=128, exclude=None,
               workload=None, exclude_percent=0.0, exclude_seed=0):
    """
    Select llama.cpp pp<prompt>/tg<generate> before aggregation (default 512/128).
    Exact phases are retained in `workload`. A live MILC run can select its benchmark by
    device, lattice and step count before aggregation.

    If `exclude` is given, drop raw runs whose path, platform, or GPU matches that
    case-insensitive regex before deduplication and aggregation.

    The same build measured more than once on a platform becomes one row with
    the mean performance; `runs` says how many measurements it is based on.

    `relative` is the performance relative to the best run of the same
    application on the same platform: 1.0 is the best measured build there,
    0.9 is 10 % slower.

    """
    if prompt <= 0 or generate <= 0:
        raise ValueError("prompt and generate must be positive token counts")
    pattern = re.compile(exclude, re.IGNORECASE) if exclude else None
    # Only the selected project needs a flag catalog; importing the pipeline and
    # asking for CLI help must also work without any catalogs being present.
    if app is not None:
        flag_catalog(app)
    # Read each application's local results by default; explicit paths override them.
    paths = paths or ([DEFAULT_RESULTS[app]] if app else list(DEFAULT_RESULTS.values()))
    rows = []
    excluded = 0
    excluded_platforms = set()
    for index, files in enumerate(read_runs(paths), 1):
        try:
            row = parse_run(files, app)
        except json.JSONDecodeError as error:
            if not skip_invalid_json:
                raise
            print(f"Skipping input run #{index}: malformed JSON ({error})", flush=True)
            continue
        if row is None:
            continue
        if pattern is not None and any(pattern.search(label) for label in _run_labels(files, row)):
            excluded += 1
            excluded_platforms.add(row["platform"])
            continue
        rows.append(row)
    if pattern is not None:
        platforms = ", ".join(sorted(excluded_platforms)) or "none"
        print(f"Excluded {excluded} raw runs matching {exclude!r} ({platforms})", flush=True)
    if not rows:
        suffix = f" after excluding {exclude!r}" if exclude else ""
        raise ValueError(f"no runs{' of ' + app if app else ''} found in {list(map(str, paths))}{suffix}")
    if workload is not None:
        rows = [row for row in rows if row.get("workload") == workload]
        if not rows:
            raise ValueError(f"no {app} runs match workload {workload}")
    # Filter raw runs BEFORE deduplication, averaging and target normalization.
    expected = json.dumps(sorted([(prompt, 0), (0, generate)]))
    llama = [r for r in rows if r["application"] == "llama.cpp"]
    if llama:
        for platform in sorted({r["platform"] for r in llama}):
            target = [r for r in llama if r["platform"] == platform]
            included = sum(r.get("workload") == expected for r in target)
            print(f"llama.cpp / {platform}: workload pp{prompt}/tg{generate}: "
                  f"included {included}, excluded {len(target) - included} raw runs", flush=True)
        rows = [r for r in rows if r["application"] != "llama.cpp" or r.get("workload") == expected]
        if not any(r["application"] == "llama.cpp" for r in rows):
            raise ValueError(f"no llama.cpp runs match workload pp{prompt}/tg{generate}")

    # deduplicate before filter
    seen_runs = set()
    unique_rows = []
    for row in rows:
        key = (row["application"], row["platform"], row["run_id"])
        if key not in seen_runs:
            seen_runs.add(key)
            unique_rows.append(row)
    rows = unique_rows

    if exclude_percent:
        rng = np.random.default_rng(exclude_seed)
        keep = rng.random(len(rows)) >= (exclude_percent / 100.0)
        kept_rows = [row for row, flag in zip(rows, keep) if flag]
        print(
            f"Randomly excluded {len(rows) - len(kept_rows)}/{len(rows)} raw runs "
            f"({exclude_percent}%, seed={exclude_seed}; kept {len(kept_rows)})",
            flush=True,
        )
        if not kept_rows:
            raise ValueError(
                f"excluding {exclude_percent}% of {len(rows)} raw runs with seed {exclude_seed} left 0 runs"
            )
        rows = kept_rows

    for application_name in sorted({r["application"] for r in rows}):
        flag_catalog(application_name)
    table = pd.DataFrame(rows)

    # An option missing from a run was not passed, so CMake used its default.
    # (Options of other applications are "default" everywhere and dropped before training.)
    cfg_cols = [c for c in table.columns if c.startswith(CFG)]
    table[cfg_cols] = table[cfg_cols].fillna(DEFAULT)
    # One name per build: omitted options → the value CMake used, options without effect → DEFAULT,
    # so that the same build is one row below and one category for the models (see canonical)
    for application_name, index in table.groupby("application").groups.items():
        if not hasattr(APPS.get(application_name), "inert"):
            continue
        rows = table.loc[index]
        options = [strip(c) for c in cfg_cols]
        configs = [canonical(application_name, dict(zip(options, values)), _hardware(hardware))
                   for values, (_, hardware) in zip(rows[cfg_cols].itertuples(index=False, name=None),
                                                    rows[columns(table, HW)].iterrows())]
        table.loc[index, cfg_cols] = [[config[o] for o in options] for config in configs]

    # Average repeated measurements of the same build on the same platform.
    platform_keys = ["application", "platform"]
    if "workload" in table:
        table["workload"] = table["workload"].fillna("")
        platform_keys.append("workload")
    keys = platform_keys + cfg_cols
    aggregate = {c: "first" for c in table.columns if c not in keys}
    aggregate.update(run_id=",".join, performance="mean")
    table = table.groupby(keys, as_index=False).agg(aggregate)
    table["runs"] = table["run_id"].str.count(",") + 1

    best = table.groupby(platform_keys)["performance"].transform("max")
    table["relative"] = table["performance"] / best
    return table


# only the options of one application: the others are "default" in all its rows
def app_options(table):
    return table.loc[:, (table != DEFAULT).any() | ~table.columns.str.startswith(CFG)]


def columns(table, prefix):
    return [c for c in table.columns if c.startswith(prefix)]


# cfg.GGML_LTO" -> "GGML_LTO"; names without a prefix stay as they are.
def strip(column):
    return column.split(".", 1)[-1]


# a configuration the way the application's build takes it, e.g. "-DGGML_LTO=ON"
def describe(app, config):
    return " ".join(APPS[app].build_argument(o, v) for o, v in config.items() if v != DEFAULT)


# Print the table for a look at the data. From the repository root: python -m ml.load path_to_a_folder_with_all_zips_or_folders
if __name__ == "__main__":
    import sys

    table = load_table(sys.argv[1:])
    for app, runs in table.groupby("application"):
        runs = app_options(runs)
        print(f"== {app}: {len(runs)} rows (one per distinct build and platform), "
              f"{runs['platform'].nunique()} platform(s)\n")
        print(runs.head(3).T.to_string(max_colwidth=25))

        # The interesting part: only the options that differ between builds.
        varying = [c for c in columns(runs, CFG) if runs[c].nunique() > 1]
        print("\nOptions that differ between builds:\n")
        print(runs[["platform"] + varying + ["runs", "performance", "relative"]]
              .rename(columns=strip).sort_values(["platform", "relative"], ascending=[True, False])
              .round(3).to_string(index=False), end="\n\n")
