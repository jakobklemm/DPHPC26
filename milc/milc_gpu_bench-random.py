#!/usr/bin/env python3
"""GPU (MILC + QUDA, clang for CPU and CUDA code) version of milc_bench-random.py: same seed, harmonic
toggle counts, resampling of invalid or duplicate configurations, execution list and resume behaviour.

Catalog sections (first value = baseline): device.CUDA + cpu -> MILC CMake, compiler -> MILC compiler
flags, quda -> QUDA CMake, cuda_compiler -> clang CUDA flags (`cuda:` names). Each configuration is built
and benchmarked by milc_gpu_bench-profile.py.
"""

import argparse
import importlib.util
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import platform

from filter_milc_performance_flags import NEEDS, NO_EFFECT, compiles, cpu_info as team_cpu_info

ROOT = Path(__file__).resolve().parent
SEED = 20261021
DEFAULT_COUNT = 50
KINDS = ("cmake", "compiler_flags", "quda", "cuda_flags")
_spec = importlib.util.spec_from_file_location("milc_cpu_random", ROOT / "milc_bench-random.py")
cpu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cpu)
save_json, positive_int = cpu.save_json, cpu.positive_int


def filter_catalog(catalog, architecture, features):
    """Like filter_milc_performance_flags.filter_catalog, for the CUDA device and the QUDA sections.
    x86-64 hosts: the team's CPU feature checks; aarch64 hosts (GB10): flags only have to compile."""
    if architecture not in {"x86_64", "amd64", "aarch64"}:
        raise ValueError("an x86-64 or aarch64 host is required")
    needs = NEEDS if architecture != "aarch64" else {}
    compiler = {}
    for name, values in catalog["compiler"].items():
        kept = [v for v in values if v == "default" or (needs.get(v, set()) <= features and compiles(v))]
        if not kept or kept[0] != values[0]:
            raise ValueError(f"baseline of {name} is not supported here")
        compiler[name] = kept
    cmake = {**catalog["device"]["CUDA"], **catalog["cpu"]}
    cmake = {n: [x for x in v if x not in NO_EFFECT.get(n, ())] for n, v in cmake.items()}
    options = {"cmake": cmake, "compiler_flags": compiler, "quda": dict(catalog["quda"]),
               "cuda_flags": dict(catalog["cuda_compiler"])}
    names = set().union(*(o.keys() for o in options.values()))
    options["invalid_combinations"] = [r for r in catalog.get("invalid_combinations", []) if r.keys() <= names]
    return options


def cpu_info():
    """The team's lscpu reader; on ARM hosts whose lscpu lists no flags, /proc/cpuinfo "Features"."""
    try:
        return team_cpu_info()
    except RuntimeError:
        line = next(l for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("Features"))
        return platform.machine().lower(), set(line.partition(":")[2].lower().split())


def flat(config):
    return {n: v for k in KINDS for n, v in config[k].items()}


def valid(config, rules):
    values = flat(config)
    return not any(all(values.get(n) == v for n, v in rule.items()) for rule in rules)


def space(options):
    base = {k: {n: v[0] for n, v in options[k].items()} for k in KINDS}
    candidates = [(k, n) for k in KINDS for n, v in options[k].items() if len(v) > 1]
    return base, candidates


def configuration(base, changes):
    config = {"device": "cuda", "compiler": "clang++", **{k: base[k].copy() for k in KINDS}}
    for (kind, name), value in changes:
        config[kind][name] = value
    return config


def sweep_configurations(options):
    """Baseline, then every alternative value alone."""
    base, candidates = space(options)
    groups = [[]] + [[((k, n), v)] for k, n in candidates for v in options[k][n][1:]]
    seen = []
    for group in groups:
        config = configuration(base, group)
        if valid(config, options["invalid_combinations"]) and config not in seen:
            seen.append(config)
            yield {"phase": "sweep", "config": config}


def random_configurations(options, count, min_flags=2):
    if count < 0:
        raise ValueError("count must be non-negative")
    if min_flags < 2:
        raise ValueError("min_flags must be at least 2")
    rng = random.Random(SEED)
    base, candidates = space(options)
    if count > 0 and len(candidates) < min_flags:
        raise ValueError(f"Only {len(candidates)} selectable options (need at least {min_flags})")
    counts = range(min_flags, len(candidates) + 1)
    weights = [1 / (k + 1) for k in counts]
    seen = set()
    for _ in range(count):
        for _attempt in range(10_000):
            toggles = rng.choices(counts, weights=weights, k=1)[0]
            choices = rng.sample(candidates, toggles)
            config = configuration(base, [((k, n), rng.choice(options[k][n][1:])) for k, n in choices])
            key = json.dumps(config, sort_keys=True)
            if key not in seen and valid(config, options["invalid_combinations"]):
                seen.add(key)
                yield {"phase": "random", "config": config}
                break
        else:
            raise ValueError("Could not sample a unique valid configuration after 10000 attempts")


def gpu_info():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total",
                                   "--format=csv,noheader"], text=True).splitlines()[0]
    name, cap, driver, memory = [x.strip() for x in out.split(",")]
    return name, float(cap), driver, memory


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("sweep", "random"))
    p.add_argument("--count", type=positive_int, default=DEFAULT_COUNT, help="random mode only")
    p.add_argument("--min-flags", type=int, default=2,
                   help="random mode: at least this many changes (default 2; must be at least 2)")
    p.add_argument("--flags-file", type=Path, default=ROOT / "flags-1080ti-clang.json")
    p.add_argument("--arch", required=True, help="e.g. sm_61")
    p.add_argument("--lattice", type=int, default=16, help="L of the L^4 lattice")
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/milc-gpu-build"))
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--workers", type=positive_int, default=4)
    p.add_argument("--threads", type=positive_int, default=8)
    p.add_argument("--steps", type=positive_int, default=10)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repetitions", type=positive_int, default=3)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-failed", action="store_true", help="on resume, do not retry failed entries")
    p.add_argument("--skip-config", action="append", default=[], metavar="NAME=VALUE",
                   help="record entries with this option value as skipped instead of running them (budget); "
                        "the plan itself does not change")
    args = p.parse_args()
    if args.mode == "random" and args.min_flags < 2:
        p.error("--min-flags must be at least 2")
    results = args.results_dir.resolve()
    architecture, features = cpu_info()
    options = filter_catalog(json.loads(args.flags_file.read_text()), architecture, features)
    if options["quda"]["QUDA_GPU_ARCH"][0] != args.arch:
        p.error(f"--arch {args.arch} does not match the catalog's QUDA_GPU_ARCH")
    plan = list(sweep_configurations(options) if args.mode == "sweep"
                else random_configurations(options, args.count, args.min_flags))
    total = len(plan)
    record_file = results / f"{args.mode}-executions.json"
    records = json.loads(record_file.read_text()) if record_file.exists() else []
    if len(records) > total:
        p.error("--count is smaller than the saved execution list")
    for i, record in enumerate(records):
        if record["config"] != plan[i]["config"]:
            p.error(f"Execution {i + 1} differs from this run: {record_file}")
    done = sum(r["status"] == "completed" for r in records)
    skipped = sum(r["status"] == "skipped" for r in records)
    print(f"{args.mode}: {total} configurations, {done} completed, {len(records) - done - skipped} failed, "
          f"{skipped} skipped (seed {SEED})", flush=True)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    settings = {"device": "cuda", "arch": args.arch, "lattice": args.lattice, "threads": args.threads,
                "steps": args.steps, "warmup": args.warmup, "repetitions": args.repetitions,
                "workers": args.workers, "inputs": (ROOT / "inputs_bench.template").read_text(),
                "sampling": "harmonic-toggle-count-unique-v1" if args.mode == "random" else "harmonic-toggle-count-v1",
                "min_flags": args.min_flags if args.mode == "random" else 0, "seed": SEED,
                "options": options}
    settings_file = results / f"{args.mode}-settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        p.error(f"Run settings changed: use a different --results-dir or remove {settings_file}")
    save_json(settings_file, settings)
    cap = args.arch.removeprefix("sm_")
    system_file = results / f"host-system-cuda-{cap}.json"
    if not system_file.exists():
        lscpu = subprocess.check_output(["lscpu"], text=True)
        model = next((l.partition(":")[2].strip() for l in lscpu.splitlines()
                      if l.lower().startswith("model name")), "")
        name, compute_cap, driver, memory = gpu_info()
        # Same layout as the other apps' host-system-cuda-*.json ("CUDA device" = platform name suffix).
        save_json(system_file, {
            "CPU Info": {"Architecture": architecture, "Model Name": model, "Flags": sorted(features)},
            "Compilers": {"c": {"clang": "installed"}, "cxx": {"clang++": "installed"}},
            "GPU Backends": {"Cuda": {"version": "enabled"}},
            "Accelerators": {"Accelerators": {"nvidia": [{"gpu": "CUDA device", "compute_cap": compute_cap}]}},
            "GPU": {"name": name, "driver": driver, "memory": memory}})
    for index, item in enumerate(plan):
        previous = records[index] if index < len(records) else None
        if previous and (previous["status"] in ("completed", "skipped") or args.skip_failed):
            continue
        changed = [f"{n}={v}" for k in KINDS for n, v in item["config"][k].items() if v != options[k][n][0]]
        values = flat(item["config"])
        skip = [s for s in args.skip_config if values.get(s.partition("=")[0]) == s.partition("=")[2]]
        if skip:
            record = {"phase": args.mode, "config": item["config"], "status": "skipped",
                      "skip_reason": "not run (GPU budget): " + ", ".join(skip)}
            if previous:
                record["previous_attempts"] = [*previous.get("previous_attempts", []), {
                    k: previous[k] for k in ("results_directory", "elapsed_seconds", "status", "exit_code")
                    if k in previous}]
                records[index] = record
            else:
                records.append(record)
            save_json(record_file, records)
            print(f"\nSkipping {index + 1}/{total}: {', '.join(changed)} ({', '.join(skip)})", flush=True)
            continue
        print(f"\n{'Retrying' if previous else 'Execution'} {index + 1}/{total}: "
              f"{', '.join(changed) or 'baseline'}", flush=True)
        command = [sys.executable, str(ROOT / "milc_gpu_bench-profile.py"),
                   "--build-dir", str(args.build_dir), "--results-dir", str(results),
                   "--system-info", str(system_file), "--config", json.dumps(item["config"]),
                   "--arch", args.arch, "--lattice", str(args.lattice),
                   "--workers", str(args.workers), "--threads", str(args.threads),
                   "--steps", str(args.steps), "--warmup", str(args.warmup),
                   "--repetitions", str(args.repetitions)]
        start = time.monotonic()
        directory = None
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith("Run directory: "):
                    directory = Path(line.removeprefix("Run directory: ").strip())
            code = process.wait()
        if directory is None:
            print("No run directory reported; nothing recorded.", file=sys.stderr, flush=True)
            return 1
        record = {"phase": args.mode, "config": item["config"], "results_directory": directory.name,
                  "elapsed_seconds": round(time.monotonic() - start, 3),
                  "status": "failed" if code else "completed"}
        if code:
            record["exit_code"] = code
        if previous:
            record["previous_attempts"] = [*previous.get("previous_attempts", []), {
                k: previous[k] for k in ("results_directory", "elapsed_seconds", "status", "exit_code")
                if k in previous}]
            records[index] = record
        else:
            records.append(record)
        save_json(record_file, records)
    failed = sum(r["status"] == "failed" for r in records)
    skipped = sum(r["status"] == "skipped" for r in records)
    print(f"{args.mode} finished: {len(records) - failed - skipped}/{total} completed, {failed} failed, "
          f"{skipped} skipped; "
          f"execution list: {record_file}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
