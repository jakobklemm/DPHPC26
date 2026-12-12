#!/usr/bin/env python3
"""GROMACS version of llama_slurm.py: build and benchmark one baseline build of GROMACS 2026.4 on a cluster GPU.

Modes (as for llama.cpp):
  --baseline [--toolchain clang|nvcc]   the documented build from gromacs.json (README.md, "GROMACS 2026.4")
  --custom --config <llm_baseline JSON> the build an LLM recommended, e.g. llm_baseline/GPT_6.2_Medium/gromacs/
                                         nvidia-gb10.json; its options are passed to CMake unchanged, plus only
                                         the switches clang needs to compile CUDA at all (same as the clang
                                         baseline and every clang campaign build)

The benchmark is the one of the GPU campaigns and of active sampling (ml/live_gromacs.py): water_0096.tpr,
50000 steps, GPU-resident, 1 warmup + 3 measured mdruns, ns/day = mean of the measured runs. mdrun threads:
all CPUs of the job on GB10 (as the GB10 campaign and active sampling), physical cores elsewhere.

  ./baselines/gromacs_slurm.py --baseline --toolchain clang --device gb10
  ./baselines/gromacs_slurm.py --custom --config llm_baseline/GPT_6.2_Medium/gromacs/nvidia-gb10.json \
      --device gb10 --name gpt62

Run folder (build.json, benchmark.json, build.log, benchmark/<run>/md.log, system.json):
/scratch/users/$USER/baselines/gromacs/<device>/<name>-<UTC time>/
"""

import argparse
import hashlib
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

_baselines_dir = Path(os.environ["REPO_DIR"]) / "baselines" if os.environ.get("REPO_DIR") else Path(__file__).resolve().parent
sys.path.insert(0, str(_baselines_dir))
sys.path.insert(0, str(_baselines_dir.parent))

from llama_common import load_config_json, locate_repo_dir  # noqa: E402
from llama_slurm import SLURM_DEVICES, setup_cluster_env  # noqa: E402

GROMACS_SHARED = Path(os.environ.get("GROMACS_SHARED", "/scratch/users/tlemagnan/gromacs-campaign/gromacs"))
GROMACS_CCCL = Path(os.environ.get("GROMACS_CCCL", "/scratch/users/tlemagnan/clang-cuda-test/cccl-3.4.3"))
TPR_SHA256 = "ffaeb36ad0f1772b5a3ec3610639705724e3f4dbd5d05fbd22dd3f05bbda2203"
FFTW_MD5 = "8ccbf6a5ea78a16dbc3e1306e234cc5c"
CUDA_ARCH = {"1080ti": "61", "2080ti": "75", "5060ti": "120", "gb10": "121"}
USER = os.environ.get("USER", "user")


def physical_cores() -> int:
    """Physical cores among the CPUs of the job (docker/sample.py: the campaigns' OpenMP thread count)."""
    cpus = os.sched_getaffinity(0)
    try:
        text = subprocess.check_output(["lscpu", "-p=CPU,CORE"], text=True)
        core = dict(line.split(",") for line in text.splitlines() if not line.startswith("#"))
        return len({core[str(cpu)] for cpu in cpus}) or len(cpus)
    except (OSError, subprocess.SubprocessError, KeyError, ValueError):
        return len(cpus)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def clang_cuda_switches(arch: str, cuda_home: str, libomp: str) -> dict[str, str]:
    """The switches clang needs to compile GROMACS' CUDA code (gromacs.json toolchains.clang)."""
    cccl = GROMACS_CCCL
    return {
        "CMAKE_C_COMPILER": "clang",
        "CMAKE_CXX_COMPILER": "clang++",
        "GMX_CLANG_CUDA": "ON",
        "CMAKE_CUDA_COMPILER": "clang++",
        "CMAKE_CUDA_ARCHITECTURES": arch,
        "CMAKE_CUDA_FLAGS": " ".join([
            f"--cuda-path={cuda_home}", f"--cuda-gpu-arch=sm_{arch}", "--no-offload-new-driver",
            "-Wno-unknown-cuda-version", f"-I{cccl}/cub", f"-I{cccl}/thrust", f"-I{cccl}/libcudacxx/include",
            "-DCCCL_DISABLE_NVFP4_SUPPORT", "-DCCCL_DISABLE_NVFP6_SUPPORT", "-DCCCL_DISABLE_NVFP8_SUPPORT"]),
        "OpenMP_CUDA_FLAGS": "-fopenmp=libomp",
        "OpenMP_CUDA_LIB_NAMES": "omp",
        "OpenMP_omp_LIBRARY": libomp,
    }


def cmake_options(mode: str, toolchain: str, cfg: dict, device: str) -> dict[str, str]:
    arch, cuda_home = CUDA_ARCH[device], os.environ["CUDA_HOME"]
    fftw = {"GMX_BUILD_OWN_FFTW_URL": str(GROMACS_SHARED / "fftw-3.3.10.tar.gz"),   # offline node: same tarball
            "GMX_BUILD_OWN_FFTW_MD5": FFTW_MD5}
    if mode == "baseline" and toolchain == "nvcc":
        # As documented: system gcc/g++ (CMake's default cc/c++), nvcc, Release by default
        return {"GMX_BUILD_OWN_FFTW": "ON", "GMX_GPU": "CUDA", "CUDAToolkit_ROOT": cuda_home, **fftw}
    libomp = subprocess.run(["clang++", "-print-file-name=libomp.so"], capture_output=True, text=True,
                            check=True).stdout.strip()
    switches = clang_cuda_switches(arch, cuda_home, libomp)
    if mode == "baseline":
        return {"GMX_BUILD_OWN_FFTW": "ON", "GMX_GPU": "CUDA", "CUDAToolkit_ROOT": cuda_home, **switches, **fftw}
    # LLM config: its options unchanged; the clang-CUDA switches only where it sets nothing itself
    options = {key: ("ON" if value is True else "OFF" if value is False else str(value)) for key, value in cfg.items()}
    if options.get("GMX_GPU", "CUDA").upper() != "CUDA":
        raise SystemExit("the GPU benchmark needs GMX_GPU=CUDA")
    for key, value in {"GMX_GPU": "CUDA", "CUDAToolkit_ROOT": cuda_home, **switches}.items():
        options.setdefault(key, value)
    if options.get("GMX_BUILD_OWN_FFTW", "OFF").upper() == "ON":
        options.update(fftw)
    return options


def run_in_allocation(args, cfg: dict) -> int:
    setup_cluster_env(args.device)
    source = GROMACS_SHARED / "gromacs-src"
    tpr = GROMACS_SHARED / "inputs" / "water_0096.tpr"
    if sha256(tpr) != TPR_SHA256:
        raise SystemExit(f"{tpr} differs from the campaign input")
    mode = "baseline" if args.baseline else "custom"
    toolchain = args.toolchain if args.baseline else "clang"
    name = args.name or (f"official-{toolchain}" if args.baseline else "llm")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(args.output_dir or f"/scratch/users/{USER}/baselines/gromacs/{args.device}") / f"{name}-{stamp}"
    output.mkdir(parents=True)
    build = Path(f"/tmp/{USER}-gromacs-baseline-{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    shutil.rmtree(build, ignore_errors=True)
    cpus = len(os.sched_getaffinity(0))
    threads = args.threads or (cpus if args.device == "gb10" else physical_cores())

    options = cmake_options(mode, toolchain, cfg, args.device)
    configure = ["cmake", "-S", str(source), "-B", str(build), "-G", "Unix Makefiles",
                 *(f"-D{key}={value}" for key, value in options.items())]
    compile_command = ["cmake", "--build", str(build), "--target", "gmx", "-j", str(cpus)]
    bench_args = ["-ntmpi", "1", "-ntomp", str(threads), "-pin", "on", "-nb", "gpu", "-pme", "gpu",
                  "-bonded", "cpu", "-update", "gpu", "-nsteps", "50000", "-resethway", "-notunepme",
                  "-noconfout", "-g", "md.log"]
    record = {"name": name, "mode": mode, "toolchain": toolchain, "device": args.device,
              "job_id": os.environ.get("SLURM_JOB_ID"), "node": platform.node(), "config": cfg,
              "cmake_options": options, "configure_command": configure, "build_command": compile_command,
              "source": str(source), "tpr": str(tpr), "tpr_sha256": TPR_SHA256, "threads": threads,
              "status": "running"}
    write_json(output / "build.json", record)
    write_json(output / "system.json", {
        "node": platform.node(), "arch": platform.machine(), "cpus": cpus,
        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip(),
        "cuda_home": os.environ.get("CUDA_HOME"),
        "clang": subprocess.run(["clang++", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "gcc": (subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines() or [""])[0]})
    # The bundled FFTW build reads CFLAGS etc.; the nvcc build must find the system gcc, not clang
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CC", "CXX"}}
    timings = {}
    try:
        with (output / "build.log").open("w") as log:
            for key, command in (("configure_seconds", configure), ("compile_seconds", compile_command)):
                print("+", shlex.join(command), flush=True)
                start = time.perf_counter()
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=environment)
                timings[key] = round(time.perf_counter() - start, 1)
        binary = next(build / "bin" / b for b in ("gmx", "gmx_d") if (build / "bin" / b).is_file())
        record["gmx_version"] = subprocess.run([str(binary), "--version"], capture_output=True, text=True).stdout
        record["benchmark_command"] = [str(binary), "mdrun", "-s", str(tpr), *bench_args]
        write_json(output / "build.json", record)
        runs = []
        for index in range(4):   # 1 warmup + 3 measured
            kind, number = ("warmup", 0) if index == 0 else ("measured", index - 1)
            directory = output / "benchmark" / f"{kind}{number}"
            directory.mkdir(parents=True)
            start = time.perf_counter()
            with (directory / "mdrun.log").open("w") as log:
                subprocess.run(record["benchmark_command"], cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=1800, env={**os.environ, "GMX_MAXBACKUP": "-1"})
            text = (directory / "md.log").read_text(errors="replace")
            line = next((l for l in text.splitlines() if l.startswith("Performance:")), None)
            if line is None:
                raise RuntimeError(f"no Performance line in {directory / 'md.log'}")
            if not re.search(r"^GPU support:\s+CUDA", text, re.M):
                raise RuntimeError(f"mdrun did not use a CUDA build; see {directory / 'md.log'}")
            (directory / "ener.edr").unlink(missing_ok=True)
            runs.append({"kind": kind, "index": number, "value": float(line.split()[1]),
                         "process_s": round(time.perf_counter() - start, 3)})
            print(f"   {kind} {number}: {runs[-1]['value']} ns/day", flush=True)
        measured = [run["value"] for run in runs if run["kind"] == "measured"]
        write_json(output / "benchmark.json", {
            "metric": "ns_per_day", "unit": "ns/day", "higher_is_better": True, "aggregate": "mean",
            "mean": statistics.mean(measured), "std": statistics.stdev(measured), "n_runs": 3, "warmup_runs": 1,
            "nsteps": 50000, "threads": threads, "runs": runs})
        record.update(status="completed", performance=statistics.mean(measured))
        print(f"Result: {statistics.mean(measured):.3f} ns/day ({output})", flush=True)
        return 0
    except (OSError, subprocess.SubprocessError, RuntimeError, StopIteration) as error:
        record.update(status="failed", error=str(error))
        print(f"FAILED: {error} (see {output})", flush=True)
        return 1
    finally:
        record.update(timings)
        write_json(output / "build.json", record)
        shutil.rmtree(build, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit and run GROMACS baselines via Slurm.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true", help="Documented GROMACS build (gromacs.json)")
    mode.add_argument("--custom", action="store_true", help="Exact options from --config (llm_baseline JSON)")
    parser.add_argument("--toolchain", choices=("clang", "nvcc"), default="clang", help="with --baseline")
    parser.add_argument("--device", required=True, choices=tuple(SLURM_DEVICES))
    parser.add_argument("--config", help="llm_baseline JSON file or inline JSON (required with --custom)")
    parser.add_argument("--name", help="run folder prefix (default official-<toolchain> / llm)")
    parser.add_argument("--threads", type=int, help="mdrun OpenMP threads (default: see module docstring)")
    parser.add_argument("--output-dir", help=f"default /scratch/users/{USER}/baselines/gromacs/<device>")
    parser.add_argument("--account", default=os.environ.get("ACCOUNT", "dphpc"))
    parser.add_argument("--time", default="02:00:00")
    parser.add_argument("--log-dir", default=f"/scratch/users/{USER}/baselines/logs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-in-allocation", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.custom and not args.config:
        parser.error("--custom requires --config")
    if args.baseline and args.config:
        parser.error("--baseline cannot be combined with --config")
    cfg = load_config_json(args.config) if args.config else {}
    repo_dir = locate_repo_dir()

    if args.run_in_allocation:
        return run_in_allocation(args, cfg)

    forward = ["--baseline", "--toolchain", args.toolchain] if args.baseline else \
              ["--custom", "--config", json.dumps({"config": cfg}, separators=(",", ":"))]
    forward += ["--device", args.device, "--run-in-allocation"]
    for option in ("name", "threads", "output_dir"):
        if getattr(args, option):
            forward += [f"--{option.replace('_', '-')}", str(getattr(args, option))]
    # ml/ helpers are not needed; the job runs with the active-sampling venv python of the node's architecture
    arch = SLURM_DEVICES[args.device][1]
    python = f"/scratch/users/{USER}/active-sampling/venv-{arch}/bin/python3"
    job = "-".join(["baseline-gromacs", args.device, args.name or ("official-" + args.toolchain if args.baseline else "llm")])
    sbatch = ["sbatch", f"--account={args.account}", f"--gpus={args.device}:1", f"--time={args.time}",
              f"--job-name={job}", f"--output={args.log_dir}/{job}-%j.out", f"--export=ALL,REPO_DIR={repo_dir}",
              "--wrap", shlex.join([python, str(repo_dir / "baselines" / "gromacs_slurm.py"), *forward])]
    if args.dry_run:
        print(shlex.join(sbatch))
        return 0
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    os.execvp("sbatch", sbatch)


if __name__ == "__main__":
    raise SystemExit(main())
