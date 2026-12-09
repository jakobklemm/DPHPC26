#!/usr/bin/env python3
"""Inspect an active-sampling run directory: hardware, model configs, and best results.

Works for llama.cpp and MILC sessions (chosen by "application" in session.json)."""

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def read_csv_first_row(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else None


def find_first_step_file(run_dir: Path, filename: str) -> Path | None:
    for entry in sorted(run_dir.iterdir()):
        if entry.is_dir():
            candidate = entry / filename
            if candidate.is_file():
                return candidate
    return None


def collect_step_benchmarks(run_dir: Path) -> list[dict[str, Any]]:
    """Collect all evaluated benchmark.json results across step directories."""
    results: list[dict[str, Any]] = []
    for entry in sorted(run_dir.iterdir()):
        if not entry.is_dir():
            continue
        bench_path = entry / "benchmark.json"
        if not bench_path.is_file():
            continue
        data = load_json(bench_path)
        if not isinstance(data, list) or not data:
            continue

        pp_entries = [x for x in data if x.get("n_prompt", 0) > 0 and x.get("n_gen", 0) == 0]
        tg_entries = [x for x in data if x.get("n_gen", 0) > 0 and x.get("n_prompt", 0) == 0]

        pp = pp_entries[0] if pp_entries else None
        tg = tg_entries[0] if tg_entries else None

        combined_ts = None
        total_ns = None
        if pp and tg and (pp["avg_ns"] + tg["avg_ns"]) > 0:
            total_tokens = pp["n_prompt"] + tg["n_gen"]
            total_ns = pp["avg_ns"] + tg["avg_ns"]
            combined_ts = total_tokens / (total_ns / 1e9)

        build_data = load_json(entry / "build.json") or {}
        results.append(
            {
                "step": entry.name,
                "pp": pp,
                "tg": tg,
                "combined_ts": combined_ts,
                "total_ns": total_ns,
                "build_perf": build_data.get("performance"),
                "config": build_data.get("config"),
                "raw": data,
            }
        )
    return results


MILC = "milc"
MILC_KEY_FLAGS = [
    "-O",
    "-march",
    "-flto",
    "-ffp-contract",
    "cuda:-O",
    "cuda:-ffp-contract",
    "cuda:-funroll-loops",
    "PRECISION",
    "MIXED_PRECISION_GPU",
    "KS_MULTICG",
    "OMP",
    "QUDA_OPENMP",
    "QUDA_DSLASH_DOUBLE_STORE",
    "QUDA_DSLASH_PREFETCH_TYPE",
    "QUDA_MAX_MULTI_BLAS_N",
    "QUDA_GPU_ARCH",
]


def is_milc(session: dict[str, Any] | None) -> bool:
    return bool(session) and session.get("application") == MILC


def collect_milc_steps(run_dir: Path) -> list[dict[str, Any]]:
    """Collect every measured MILC build (steps and prediction checks); performance = trajectories per second."""
    results: list[dict[str, Any]] = []
    for entry in sorted(run_dir.iterdir()):
        if not entry.is_dir():
            continue
        data = load_json(entry / "benchmark.json")
        if not isinstance(data, list) or not data or data[0].get("avg_trajectories_per_second") is None:
            continue
        build_data = load_json(entry / "build.json") or {}
        results.append(
            {
                "step": entry.name,
                "bench": data[0],
                "tps": data[0]["avg_trajectories_per_second"],
                "config": build_data.get("config"),
                "build": build_data,
                "raw": data,
            }
        )
    return results


def session_steps(run_dir: Path) -> list[Path]:
    """Numbered step directories (0001, 0002, ...), without the NNNN-prediction checks."""
    return [entry for entry in sorted(run_dir.iterdir()) if entry.is_dir() and entry.name.isdigit()]


def count_failed_builds(run_dir: Path) -> int:
    return sum((load_json(step / "build.json") or {}).get("status") == "failed" for step in session_steps(run_dir))


def hardware_names(run_dir: Path) -> tuple[str, str, str]:
    """CPU model, architecture and first GPU name from the first system.json (its "Discovered" part has real names)."""
    sys_path = find_first_step_file(run_dir, "system.json")
    sys_data = load_json(sys_path) if sys_path else None
    disc = sys_data.get("Discovered", sys_data) if sys_data else {}
    cpu = disc.get("CPU Info", {})
    gpu_name = "none"
    for devices in disc.get("Accelerators", {}).get("Accelerators", {}).values():
        if devices:
            gpu_name = devices[0].get("gpu", "unknown")
            break
    return cpu.get("Model Name", "unknown"), cpu.get("Architecture", "unknown"), gpu_name


def format_milc_flags(config: dict[str, Any] | None) -> str:
    if not config:
        return "unavailable"
    return ", ".join(f"{k}={config[k]}" for k in MILC_KEY_FLAGS if k in config)


def print_milc_configs(steps: list[dict[str, Any]]) -> None:
    if not steps:
        return
    bench = steps[0]["bench"]
    build = steps[0]["build"]
    git = build.get("source_git") or {}
    toolchain = build.get("toolchain") or {}
    print(
        f"Benchmark        : su3_rhmd_hisq, {bench.get('lattice', '?')} lattice, {bench.get('steps', '?')} MD steps, "
        f"{len(bench.get('warmup_trajectory_seconds', []))} warmup + "
        f"{len(bench.get('samples_trajectory_seconds', []))} measured trajectories"
    )
    print(f"MILC / QUDA      : {str(git.get('milc', 'unknown'))[:9]} / {str(git.get('quda', 'unknown'))[:9]}")
    print(f"GPU code         : {build.get('gpu_arch', 'none')} via {build.get('cuda_compiler', 'none')}")
    if toolchain.get("clang"):
        print(f"Clang            : {toolchain['clang']}")
    print(f"OpenMP Threads   : {bench.get('n_threads', 'unknown')} (compile jobs: {build.get('threads', '?')})")


def print_milc_results(run_dir: Path, steps: list[dict[str, Any]]) -> None:
    best_json = load_json(run_dir / "best.json")
    final_csv = read_csv_first_row(run_dir / "evaluation.final.csv")
    unit = (best_json or {}).get("unit", "trajectories/s")

    print_section("Summary (Overall Best)")
    if best_json:
        print(
            f"best.json        : {best_json.get('performance', 0):.4f} {unit} "
            f"(source: {best_json.get('output_source', '?')}, steps: {best_json.get('steps', '?')})"
        )
        print(f"best.json flags  : {format_milc_flags(best_json.get('config'))}")

    if final_csv and final_csv.get("final_actual_performance"):
        print(
            f"final_actual_perf: {float(final_csv['final_actual_performance']):.4f} {unit} "
            f"(final_step={final_csv.get('final_step')}, pred_count={final_csv.get('prediction_count')})"
        )

    if steps:
        best = max(steps, key=lambda s: s["tps"])
        bench = best["bench"]
        cg = bench.get("cg_iterations") or ["?"]
        print(
            f"Best Measured    : {best['tps']:.4f} trajectories/s at step {best['step']} "
            f"({bench.get('avg_trajectory_seconds', 0):.2f} ± {bench.get('stddev_trajectory_seconds', 0):.2f} s "
            f"per trajectory, {cg[0]} CG iterations)"
        )
        if best["config"]:
            print(f"  -> flags       : {format_milc_flags(best['config'])}")
        build_seconds = best["build"].get("build_time_seconds")
        if build_seconds:
            print(f"  -> build time  : {build_seconds / 60:.1f} min")

        worst = min(steps, key=lambda s: s["tps"])
        print(f"Slowest Measured : {worst['tps']:.4f} trajectories/s at step {worst['step']}")

    print(
        f"\nSteps            : {len(session_steps(run_dir))} step directories, "
        f"{count_failed_builds(run_dir)} failed builds, {len(steps)} measured builds (incl. prediction checks)"
    )


def print_milc_summary_csv(run_dir: Path, session: dict[str, Any] | None, steps: list[dict[str, Any]]) -> None:
    cpu_name, arch, gpu_name = hardware_names(run_dir)
    session = session or {}
    best_json = load_json(run_dir / "best.json")
    if best_json and best_json.get("performance") is not None:
        best_tps = f"{best_json['performance']:.4f}"
    elif steps:
        best_tps = f"{max(s['tps'] for s in steps):.4f}"
    else:
        best_tps = ""

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="")
    writer.writerow(
        [
            run_dir.name,
            cpu_name,
            arch,
            gpu_name,
            session.get("model", "unknown"),
            session.get("pretrained", "none"),
            session.get("seed", ""),
            f"{len(session_steps(run_dir))}/{session.get('steps', '?')}",
            count_failed_builds(run_dir),
            best_tps,
        ]
    )

    print_section("Summary CSV")
    print("Columns: run_id,cpu,arch,gpu,surrogate_model,pretrained,seed,steps,failed_builds,trajectories_per_s")
    print(buf.getvalue())


def print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def print_hardware(run_dir: Path, first_bench: list[dict[str, Any]] | None) -> None:
    print_section("Hardware Information")
    sys_path = find_first_step_file(run_dir, "system.json")
    sys_data = load_json(sys_path) if sys_path else None

    if sys_data:
        disc = sys_data.get("Discovered", sys_data)
        cpu = disc.get("CPU Info", {})
        print(f"CPU Model        : {cpu.get('Model Name', 'unknown')}")
        print(f"Architecture     : {cpu.get('Architecture', 'unknown')}")

        acc = disc.get("Accelerators", {}).get("Accelerators", {})
        for vendor, devices in acc.items():
            for idx, dev in enumerate(devices):
                name = dev.get("gpu", "unknown")
                cc = dev.get("compute_cap", "?")
                print(f"Accelerator [{idx}]  : {name} ({vendor}, compute_cap {cc})")

        cuda_ver = disc.get("GPU Backends", {}).get("CUDA", {}).get("version")
        if cuda_ver:
            ver_line = next(
                (line.strip() for line in cuda_ver.splitlines() if "release" in line.lower()),
                cuda_ver.splitlines()[0].strip(),
            )
            print(f"CUDA Toolkit     : {ver_line}")

        compilers = disc.get("Compilers", {})
        c_clang = compilers.get("c", {}).get("clang")
        c_gcc = compilers.get("c", {}).get("gcc")
        if c_clang and c_clang != "not found":
            print(f"Clang            : {c_clang.splitlines()[0]}")
        if c_gcc and c_gcc != "not found":
            print(f"GCC              : {c_gcc.splitlines()[0]}")

    if first_bench:
        b0 = first_bench[0]
        if "gpu_info" in b0:
            print(f"llama-bench GPU  : {b0.get('gpu_info', 'unknown')} (backends: {b0.get('backends', 'unknown')})")
        print(f"CPU Threads      : {b0.get('n_threads', 'unknown')}")


def print_configs(
    run_dir: Path,
    session: dict[str, Any] | None,
    first_bench: list[dict[str, Any]] | None,
) -> None:
    print_section("Model & Run Configurations")
    print(f"Run Directory    : {run_dir}")
    if session:
        print(f"Application      : {session.get('application', 'unknown')}")
        print(f"Surrogate Model  : {session.get('model', 'unknown')} (pretrained: {session.get('pretrained', 'none')})")
        print(f"Steps / Initial  : {session.get('steps', '?')} total / {session.get('initial', '?')} initial (seed: {session.get('seed', '?')})")
        print(f"Device / Exclude : {session.get('device', '?')} (exclude: {session.get('exclude', 'none')})")
        print(f"Workload         : {session.get('workload', '?')}")

    if first_bench:
        b0 = first_bench[0]
        model_file = Path(b0.get("model_filename", "unknown")).name
        size_gb = b0.get("model_size", 0) / (1024**3)
        params_b = b0.get("model_n_params", 0) / 1e9
        print(f"LLM Model        : {model_file} ({b0.get('model_type', 'unknown')})")
        print(f"Model Size       : {size_gb:.2f} GiB ({params_b:.2f}B params)")
        print(f"llama.cpp Commit : {b0.get('build_commit', 'unknown')}")
        print(
            f"Bench Settings   : n_batch={b0.get('n_batch')}, n_ubatch={b0.get('n_ubatch')}, "
            f"n_gpu_layers={b0.get('n_gpu_layers')}, kv_cache={b0.get('type_k')}/{b0.get('type_v')}, "
            f"flash_attn={b0.get('flash_attn')}"
        )


def format_key_flags(config: dict[str, Any] | None) -> str:
    if not config:
        return "unavailable"
    keys = [
        "-O",
        "-mcpu",
        "gpu_compiler",
        "cuda:-O",
        "GGML_CUDA_FA",
        "GGML_CUDA_FA_ALL_QUANTS",
        "GGML_CUDA_FORCE_CUBLAS",
        "GGML_CUDA_FORCE_MMQ",
        "GGML_CUDA_GRAPHS",
        "GGML_CUDA_NO_VMM",
        "GGML_LTO",
        "GGML_NATIVE",
    ]
    parts = [f"{k}={config[k]}" for k in keys if k in config]
    return ", ".join(parts)


def print_results(run_dir: Path, steps: list[dict[str, Any]]) -> None:
    best_json = load_json(run_dir / "best.json")
    final_csv = read_csv_first_row(run_dir / "evaluation.final.csv")

    print_section("Summary (Overall Best)")
    if best_json:
        print(
            f"best.json        : {best_json.get('performance', 0):.2f} {best_json.get('unit', 'tokens/s')} "
            f"(source: {best_json.get('output_source', '?')}, steps: {best_json.get('steps', '?')})"
        )
        print(f"best.json flags  : {format_key_flags(best_json.get('config'))}")

    if final_csv and final_csv.get("final_actual_performance"):
        print(
            f"final_actual_perf: {float(final_csv['final_actual_performance']):.2f} tokens/s "
            f"(final_step={final_csv.get('final_step')}, pred_count={final_csv.get('prediction_count')})"
        )

    valid_combined = [s for s in steps if s["combined_ts"] is not None]
    if valid_combined:
        best_comb = max(valid_combined, key=lambda s: s["combined_ts"])
        pp = best_comb["pp"]
        tg = best_comb["tg"]
        print(
            f"Best Evaluated   : {best_comb['combined_ts']:.2f} tokens/s at step {best_comb['step']} "
            f"(total: {best_comb['total_ns'] / 1e6:.2f} ms)"
        )
        print(
            f"  -> pp{pp['n_prompt']}       : {pp['avg_ts']:.2f} tok/s ({pp['avg_ns'] / 1e6:.2f} ms)"
        )
        print(
            f"  -> tg{tg['n_gen']}       : {tg['avg_ts']:.2f} tok/s ({tg['avg_ns'] / 1e6:.2f} ms, "
            f"{(tg['avg_ns'] / 1e6) / tg['n_gen']:.2f} ms/tok)"
        )
        if best_comb["config"]:
            print(f"  -> flags       : {format_key_flags(best_comb['config'])}")

    print_section("Best Results by Category")
    pp_steps = [s for s in steps if s["pp"] is not None]
    if pp_steps:
        best_pp = max(pp_steps, key=lambda s: s["pp"]["avg_ts"])
        pp = best_pp["pp"]
        tg = best_pp["tg"]
        label = f"pp{pp['n_prompt']}"
        print(f"Best Prompt Processing ({label}):")
        print(
            f"  Step           : {best_pp['step']}\n"
            f"  Throughput     : {pp['avg_ts']:.2f} ± {pp['stddev_ts']:.2f} tok/s\n"
            f"  Avg Runtime    : {pp['avg_ns'] / 1e6:.2f} ± {pp['stddev_ns'] / 1e6:.2f} ms"
        )
        if tg and best_pp["combined_ts"] is not None:
            print(
                f"  At same step   : tg{tg['n_gen']} = {tg['avg_ts']:.2f} tok/s ({tg['avg_ns'] / 1e6:.2f} ms), "
                f"combined = {best_pp['combined_ts']:.2f} tok/s"
            )
        if best_pp["config"]:
            print(f"  Key flags      : {format_key_flags(best_pp['config'])}")

    tg_steps = [s for s in steps if s["tg"] is not None]
    if tg_steps:
        best_tg = max(tg_steps, key=lambda s: s["tg"]["avg_ts"])
        tg = best_tg["tg"]
        pp = best_tg["pp"]
        label = f"tg{tg['n_gen']}"
        tpot = (tg["avg_ns"] / 1e6) / tg["n_gen"]
        print(f"\nBest Token Generation ({label}):")
        print(
            f"  Step           : {best_tg['step']}\n"
            f"  Throughput     : {tg['avg_ts']:.2f} ± {tg['stddev_ts']:.2f} tok/s\n"
            f"  Avg Runtime    : {tg['avg_ns'] / 1e6:.2f} ± {tg['stddev_ns'] / 1e6:.2f} ms ({tpot:.2f} ms/tok)"
        )
        if pp and best_tg["combined_ts"] is not None:
            print(
                f"  At same step   : pp{pp['n_prompt']} = {pp['avg_ts']:.2f} tok/s ({pp['avg_ns'] / 1e6:.2f} ms), "
                f"combined = {best_tg['combined_ts']:.2f} tok/s"
            )
        if best_tg["config"]:
            print(f"  Key flags      : {format_key_flags(best_tg['config'])}")

    print(f"\nEvaluated Steps  : {len(steps)} directories with benchmark.json")


def print_summary_csv(
    run_dir: Path,
    session: dict[str, Any] | None,
    first_bench: list[dict[str, Any]] | None,
    steps: list[dict[str, Any]],
) -> None:
    sys_path = find_first_step_file(run_dir, "system.json")
    sys_data = load_json(sys_path) if sys_path else None
    disc = sys_data.get("Discovered", sys_data) if sys_data else {}

    cpu = disc.get("CPU Info", {})
    cpu_name = cpu.get("Model Name", "unknown")
    arch = cpu.get("Architecture", "unknown")

    gpu_name = "unknown"
    acc = disc.get("Accelerators", {}).get("Accelerators", {})
    for devices in acc.values():
        if devices:
            gpu_name = devices[0].get("gpu", "unknown")
            break
    if gpu_name == "unknown" and first_bench:
        gpu_name = first_bench[0].get("gpu_info", "unknown")

    surrogate = session.get("model", "unknown") if session else "unknown"
    pretrained = session.get("pretrained", "none") if session else "unknown"
    llm_model = (
        Path(first_bench[0].get("model_filename", "unknown")).name
        if first_bench
        else "unknown"
    )

    best_json = load_json(run_dir / "best.json")
    valid_combined = [s for s in steps if s["combined_ts"] is not None]
    best_comb = max(valid_combined, key=lambda s: s["combined_ts"]) if valid_combined else None

    pp_tps = f"{best_comb['pp']['avg_ts']:.2f}" if best_comb and best_comb["pp"] else ""
    tg_tps = f"{best_comb['tg']['avg_ts']:.2f}" if best_comb and best_comb["tg"] else ""
    if best_json and best_json.get("performance") is not None:
        combined_tps = f"{best_json['performance']:.2f}"
    elif best_comb:
        combined_tps = f"{best_comb['combined_ts']:.2f}"
    else:
        combined_tps = ""

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="")
    writer.writerow(
        [
            run_dir.name,
            cpu_name,
            arch,
            gpu_name,
            surrogate,
            pretrained,
            llm_model,
            pp_tps,
            tg_tps,
            combined_tps,
        ]
    )

    print_section("Summary CSV")
    print("Columns: run_id,cpu,arch,gpu,surrogate_model,pretrained,llm_model,pp_tps,tg_tps,final_combined_tps")
    print(buf.getvalue())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Path to an active-* run directory")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Error: {run_dir} is not a directory")

    session = load_json(run_dir / "session.json")
    if is_milc(session):
        steps = collect_milc_steps(run_dir)
        print_hardware(run_dir, steps[0]["raw"] if steps else None)
        print_configs(run_dir, session, None)
        print_milc_configs(steps)
        print_milc_results(run_dir, steps)
        print_milc_summary_csv(run_dir, session, steps)
        return 0

    steps = collect_step_benchmarks(run_dir)
    first_bench = steps[0]["raw"] if steps else None

    print_hardware(run_dir, first_bench)
    print_configs(run_dir, session, first_bench)
    print_results(run_dir, steps)
    print_summary_csv(run_dir, session, first_bench, steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
