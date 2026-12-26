#!/usr/bin/env python3
"""Build and benchmark one GROMACS 2026.4 baseline inside the GROMACS Docker image (docker/gromacs.*.Dockerfile).

The same builds and benchmark as baselines/gromacs_slurm.py, but with the toolchain, GROMACS source, FFTW tarball,
CCCL headers and benchmark input of the image, so a baseline runs in exactly the setup of the image's active-sampling
sessions. Installed in the image as /usr/local/bin/gromacs_baseline.

Modes:
  --baseline [--toolchain clang|gcc|nvcc]   the documented build (baselines/README.md, "GROMACS 2026.4"):
                                             CPU image: cmake -DGMX_BUILD_OWN_FFTW=ON (clang: + clang/clang++),
                                             CUDA image: the clang or nvcc baseline of gromacs_slurm.py
  --custom --config <llm_baseline JSON>     the build an LLM recommended, its options passed to CMake unchanged;
                                             CUDA image: plus only the switches clang needs to compile CUDA
                                             (gromacs_slurm.py cmake_options)

Benchmark of the image's backend (ml/live_gromacs.py, as the campaigns and active sampling): CPU water_0048.tpr,
2000 steps, everything on the CPU; CUDA water_0096.tpr, 50000 steps, GPU-resident. 1 warmup + 3 measured mdruns,
ns/day = mean of the measured runs. mdrun threads: $GROMACS_THREADS or the physical cores (as sample.py);
compile jobs: $GROMACS_WORKERS or all CPUs of the container.

GMX_USE_RDTSCP: GROMACS enables it by default on x86, and mdrun aborts on a CPU (or VM, e.g. Docker Desktop on
macOS) without the rdtscp instruction. Without rdtscp in /proc/cpuinfo the script adds GMX_USE_RDTSCP=OFF where
the build does not set it, and records it in build.json "forced_options" (as the i5-1038NG7 baselines).

  docker run --rm -v "$PWD/out:/data" --entrypoint gromacs_baseline <cpu image> --baseline --device i5-1038ng7
  docker run --rm -v "$PWD/out:/data" --entrypoint gromacs_baseline <cpu image> --custom \
      --config llm_baseline/GPT_6.2_Medium/gromacs/intel-i5-1038ng7.json --device i5-1038ng7 --name gpt62
  docker run --rm --gpus all -v "$PWD/out:/data" --entrypoint gromacs_baseline <cuda image> \
      --baseline --toolchain nvcc --device 1660ti

Run folder (build.json, benchmark.json, build.log, system.json, benchmark/<run>/md.log, as gromacs_slurm.py):
<--output, default $OUTPUT_DIR or /data>/gromacs-<name>-<device>-<UTC time>/
"""

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BACKEND = os.environ.get("ACTIVE_SAMPLING_DEVICE", "cuda" if shutil.which("nvcc") else "cpu")
GROMACS_SRC = Path(os.environ.get("GROMACS_SRC", "/opt/src/gromacs"))
GROMACS_FFTW = Path(os.environ.get("GROMACS_FFTW", "/opt/gromacs/fftw-3.3.10.tar.gz"))
GROMACS_INPUTS = Path(os.environ.get("GROMACS_INPUTS", "/opt/gromacs/inputs"))
# gromacs_slurm.py takes the FFTW tarball from $GROMACS_SHARED and the CCCL headers from $GROMACS_CCCL
os.environ.setdefault("GROMACS_SHARED", str(GROMACS_FFTW.parent))
os.environ.setdefault("GROMACS_CCCL", os.environ.get("CCCL_DIR", "/opt/cccl"))

for directory in (Path(__file__).resolve().parent, Path(os.environ.get("REPO_DIR", "/workspace")) / "baselines"):
    if (directory / "gromacs_slurm.py").is_file():
        sys.path.insert(0, str(directory))
        break
import gromacs_slurm  # noqa: E402
from gromacs_slurm import FFTW_MD5, physical_cores, sha256, write_json  # noqa: E402
from llama_common import load_config_json  # noqa: E402

# ml/live_gromacs.py BENCHMARKS, MDRUN_ARGS, WARMUP/REPETITIONS, MDRUN_TIMEOUT
BENCHMARKS = {"cpu": ("water_0048.tpr", 2000, "2da18113ce528b848aaa024e8d316fd0b2fd18a96a248cafe3f50353a0d440c4"),
              "cuda": ("water_0096.tpr", 50000, gromacs_slurm.TPR_SHA256)}
MDRUN_ARGS = {"cpu": ["-nb", "cpu", "-pme", "cpu", "-bonded", "cpu", "-update", "cpu"],
              "cuda": ["-nb", "gpu", "-pme", "gpu", "-bonded", "cpu", "-update", "gpu"]}
WARMUP, REPETITIONS, MDRUN_TIMEOUT = 1, 3, 1800
TOOLCHAINS = {"cpu": ("clang", "gcc"), "cuda": ("clang", "nvcc")}
BUILD_DIR = Path("/tmp/gromacs-baseline-build")


def output(command: list[str]) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def usable_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def has_rdtscp() -> bool:
    if platform.machine() not in ("x86_64", "AMD64"):
        return True   # GMX_USE_RDTSCP is x86 only
    try:
        return bool(re.search(r"^flags\s*:.*\brdtscp\b", Path("/proc/cpuinfo").read_text(), re.M))
    except OSError:
        return True


def cuda_arch(requested: str | None) -> str:
    """sm number of GPU 0 (nvidia-smi compute_cap 7.5 -> 75) unless given."""
    if requested:
        return requested.removeprefix("sm_")
    cap = output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]).splitlines()
    if not cap or not re.fullmatch(r"\d+\.\d+", cap[0].strip()):
        raise SystemExit("cannot read the GPU's compute capability with nvidia-smi; pass --cuda-arch "
                         "(and run the container with --gpus all)")
    return cap[0].strip().replace(".", "")


def as_cmake(value) -> str:
    return "ON" if value is True else "OFF" if value is False else str(value)


def cmake_options(mode: str, toolchain: str, cfg: dict, arch: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """CMake options of the build and the options this script forced (GMX_USE_RDTSCP)."""
    fftw = {"GMX_BUILD_OWN_FFTW_URL": str(GROMACS_FFTW), "GMX_BUILD_OWN_FFTW_MD5": FFTW_MD5}
    forced = {} if has_rdtscp() else {"GMX_USE_RDTSCP": "OFF"}
    if BACKEND == "cuda":
        # Exactly the options of gromacs_slurm.py, for this image's GPU
        gromacs_slurm.CUDA_ARCH["docker"] = arch
        options = gromacs_slurm.cmake_options(mode, toolchain, cfg, "docker")
        forced = {key: value for key, value in forced.items() if key not in options}
        fftw_keys = {key: options.pop(key) for key in list(fftw) if key in options}
        return {**options, **forced, **fftw_keys}, forced
    if mode == "baseline":
        # As documented (quick and dirty installation); clang: only the compiler choice added
        options = {"GMX_BUILD_OWN_FFTW": "ON"}
        if toolchain == "clang":
            options.update(CMAKE_C_COMPILER="clang", CMAKE_CXX_COMPILER="clang++")
        return {**options, **forced, **fftw}, forced
    options = {key: as_cmake(value) for key, value in cfg.items()}
    if options.get("GMX_GPU", "OFF").upper() != "OFF":
        raise SystemExit(f"GMX_GPU={options['GMX_GPU']} needs the CUDA image; this is the CPU image")
    forced = {key: value for key, value in forced.items() if key not in options}
    options.update(forced)
    if options.get("GMX_BUILD_OWN_FFTW", "OFF").upper() == "ON":
        options.update(fftw)
    return options, forced


def cpu_model() -> str:
    """/proc/cpuinfo model name (x86); else lscpu's Model name, or Vendor ID + Model (ARM)."""
    fields = {}
    for line in output(["lscpu"]).splitlines():
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    try:
        text = Path("/proc/cpuinfo").read_text(errors="replace")
        if match := re.search(r"^model name\s*:\s*(.+)$", text, re.M):
            return match.group(1).strip()
    except OSError:
        pass
    if fields.get("Model name", "-") not in ("", "-"):
        return fields["Model name"]
    return " ".join(filter(None, (fields.get("Vendor ID"), f"model {fields['Model']}" if "Model" in fields else "")))


def system_facts(cpus: int, environment: str) -> dict:
    facts = {"node": platform.node(), "arch": platform.machine(), "cpus": cpus, "cpu_model": cpu_model(),
             "physical_cores": physical_cores(),
             "gpu": output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"])
             if BACKEND == "cuda" else "",
             "clang": (output(["clang++", "--version"]).splitlines() or [""])[0],
             "gcc": (output(["gcc", "--version"]).splitlines() or [""])[0],
             "environment": environment}
    if BACKEND == "cuda":
        facts["cuda_home"] = os.environ.get("CUDA_HOME")
        facts["nvcc"] = (output(["nvcc", "--version"]).splitlines() or [""])[-1]
    return facts


def run(args, cfg: dict) -> int:
    input_name, nsteps, tpr_sha256 = BENCHMARKS[BACKEND]
    tpr = GROMACS_INPUTS / input_name
    if sha256(tpr) != tpr_sha256:
        raise SystemExit(f"{tpr} differs from the campaign input")
    if not (GROMACS_SRC / "CMakeLists.txt").is_file():
        raise SystemExit(f"GROMACS source tree missing: {GROMACS_SRC}")
    mode = "baseline" if args.baseline else "custom"
    toolchain = args.toolchain if args.baseline else "clang"
    if toolchain not in TOOLCHAINS[BACKEND]:
        raise SystemExit(f"--toolchain {toolchain} is not available in the {BACKEND} image "
                         f"(choose from {', '.join(TOOLCHAINS[BACKEND])})")
    name = args.name or (f"official-{toolchain}" if args.baseline else "llm")
    arch = cuda_arch(args.cuda_arch) if BACKEND == "cuda" else None
    options, forced = cmake_options(mode, toolchain, cfg, arch)

    cpus = usable_cpus()
    threads = args.threads or int(os.environ.get("GROMACS_THREADS") or physical_cores())
    workers = args.workers or int(os.environ.get("GROMACS_WORKERS") or cpus)
    configure = ["cmake", "-S", str(GROMACS_SRC), "-B", str(BUILD_DIR), "-G", "Unix Makefiles",
                 *(f"-D{key}={value}" for key, value in options.items())]
    compile_command = ["cmake", "--build", str(BUILD_DIR), "--target", "gmx", "-j", str(workers)]
    bench_args = ["-ntmpi", "1", "-ntomp", str(threads), "-pin", "on", *MDRUN_ARGS[BACKEND],
                  "-nsteps", str(nsteps), "-resethway", "-notunepme", "-noconfout", "-g", "md.log"]
    if args.dry_run:
        for command in (configure, compile_command, [str(BUILD_DIR / "bin" / "gmx"), "mdrun", "-s", str(tpr),
                                                     *bench_args]):
            print(shlex.join(command))
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = Path(args.output or os.environ.get("OUTPUT_DIR") or "/data") / f"gromacs-{name}-{args.device}-{stamp}"
    folder.mkdir(parents=True)
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    record = {"name": name, "mode": mode, "toolchain": toolchain, "device": args.device, "backend": BACKEND,
              "job_id": None, "node": platform.node(), "config": cfg, "cmake_options": options,
              "forced_options": forced, "configure_command": configure, "build_command": compile_command,
              "source": str(GROMACS_SRC), "tpr": str(tpr), "tpr_sha256": tpr_sha256, "threads": threads,
              "status": "running"}
    write_json(folder / "build.json", record)
    write_json(folder / "system.json", system_facts(cpus, args.environment))
    # The bundled FFTW build reads CFLAGS etc.; the gcc/nvcc builds must find the system gcc, not clang
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CC", "CXX"}}
    timings = {}
    try:
        with (folder / "build.log").open("w") as log:
            for key, command in (("configure_seconds", configure), ("compile_seconds", compile_command)):
                print("+", shlex.join(command), flush=True)
                start = time.perf_counter()
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=environment)
                timings[key] = round(time.perf_counter() - start, 1)
        binary = next(BUILD_DIR / "bin" / b for b in ("gmx", "gmx_d") if (BUILD_DIR / "bin" / b).is_file())
        record["gmx_version"] = output([str(binary), "--version"])
        record["benchmark_command"] = [str(binary), "mdrun", "-s", str(tpr), *bench_args]
        write_json(folder / "build.json", record)
        runs = []
        for index in range(WARMUP + REPETITIONS):
            kind, number = ("warmup", index) if index < WARMUP else ("measured", index - WARMUP)
            directory = folder / "benchmark" / f"{kind}{number}"
            directory.mkdir(parents=True)
            start = time.perf_counter()
            with (directory / "mdrun.log").open("w") as log:
                subprocess.run(record["benchmark_command"], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=MDRUN_TIMEOUT, env={**os.environ, "GMX_MAXBACKUP": "-1"})
            text = (directory / "md.log").read_text(errors="replace")
            line = next((l for l in text.splitlines() if l.startswith("Performance:")), None)
            if line is None:
                raise RuntimeError(f"no Performance line in {directory / 'md.log'}")
            if BACKEND == "cuda" and not re.search(r"^GPU support:\s+CUDA", text, re.M):
                raise RuntimeError(f"mdrun did not use a CUDA build; see {directory / 'md.log'}")
            (directory / "ener.edr").unlink(missing_ok=True)
            runs.append({"kind": kind, "index": number, "value": float(line.split()[1]),
                         "process_s": round(time.perf_counter() - start, 3)})
            print(f"   {kind} {number}: {runs[-1]['value']} ns/day", flush=True)
        measured = [entry["value"] for entry in runs if entry["kind"] == "measured"]
        write_json(folder / "benchmark.json", {
            "metric": "ns_per_day", "unit": "ns/day", "higher_is_better": True, "aggregate": "mean",
            "mean": statistics.mean(measured), "std": statistics.stdev(measured), "n_runs": REPETITIONS,
            "warmup_runs": WARMUP, "nsteps": nsteps, "threads": threads, "runs": runs})
        record.update(status="completed", performance=statistics.mean(measured))
        print(f"Result: {statistics.mean(measured):.3f} ns/day ({folder})", flush=True)
        return 0
    except (OSError, subprocess.SubprocessError, RuntimeError, StopIteration) as error:
        record.update(status="failed", error=str(error))
        print(f"FAILED: {error} (see {folder})", flush=True)
        return 1
    finally:
        record.update(timings)
        write_json(folder / "build.json", record)
        if not args.keep_build:
            shutil.rmtree(BUILD_DIR, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=f"Build and benchmark a GROMACS baseline in this image ({BACKEND} backend).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true", help="documented GROMACS build (baselines/gromacs.json)")
    mode.add_argument("--custom", action="store_true", help="exact options from --config (llm_baseline JSON)")
    parser.add_argument("--toolchain", choices=("clang", "gcc", "nvcc"), default="clang",
                        help="with --baseline: clang (default), gcc (CPU image) or nvcc (CUDA image)")
    parser.add_argument("--config", help="llm_baseline JSON file or inline JSON (required with --custom); the "
                                         "image has llm_baseline/GPT_6.2_Medium/gromacs/ and "
                                         "baselines/llm_fixed/GPT_6.2_Medium-fixed/gromacs/ in /workspace")
    parser.add_argument("--device", default="docker", help="machine label for the run folder, e.g. i5-1038ng7")
    parser.add_argument("--name", help="run name (default official-<toolchain> / llm)")
    parser.add_argument("--cuda-arch", help="CUDA image: sm number, e.g. 75 (default: GPU 0 via nvidia-smi)")
    parser.add_argument("--threads", type=int, help="mdrun OpenMP threads (default $GROMACS_THREADS or physical cores)")
    parser.add_argument("--workers", type=int, help="parallel compile jobs (default $GROMACS_WORKERS or all CPUs)")
    parser.add_argument("--environment", default=f"Docker container, GROMACS {BACKEND} image",
                        help="free text for system.json, e.g. 'Docker Desktop on macOS (Linux VM)'")
    parser.add_argument("--output", help="parent folder of the run folder (default $OUTPUT_DIR or /data)")
    parser.add_argument("--keep-build", action="store_true", help=f"keep {BUILD_DIR} after the run")
    parser.add_argument("--dry-run", action="store_true", help="print the configure, build and mdrun commands")
    args = parser.parse_args()
    if args.custom and not args.config:
        parser.error("--custom requires --config")
    if args.baseline and args.config:
        parser.error("--baseline cannot be combined with --config")
    return run(args, load_config_json(args.config) if args.config else {})


if __name__ == "__main__":
    raise SystemExit(main())
