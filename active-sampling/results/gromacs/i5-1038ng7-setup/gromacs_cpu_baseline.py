#!/usr/bin/env python3
"""CPU port of baselines/gromacs_slurm.py --baseline --toolchain clang (gromacs-active-sampling branch).

Runs inside the GROMACS CPU active-sampling image (docker/gromacs.cpu.Dockerfile), so source, FFTW tarball,
input and clang 22 are exactly those of the sessions. Differences to the GPU script, all taken from the CPU
sessions (ml/live_gromacs.py, docker/sample.py):
  - no CUDA: the documented build is `cmake -DGMX_BUILD_OWN_FFTW=ON` (GMX_GPU defaults to OFF), with clang
  - benchmark: water_0048.tpr, 2000 steps, -nb/-pme/-bonded/-update cpu, 1 warmup + 3 measured mdruns
  - mdrun threads: physical cores from lscpu (docker/sample.py), compile jobs: all usable CPUs

  docker run --rm -v "$PWD:/w:ro" -v "$OUT:/out" --entrypoint python3 <image> /w/gromacs_cpu_baseline.py \
      --device i5-1038ng7 --output /out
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
import time
from pathlib import Path

SOURCE = Path(os.environ.get("GROMACS_SRC", "/opt/src/gromacs"))
FFTW = Path(os.environ.get("GROMACS_FFTW", "/opt/gromacs/fftw-3.3.10.tar.gz"))
TPR = Path(os.environ.get("GROMACS_INPUTS", "/opt/gromacs/inputs")) / "water_0048.tpr"
TPR_SHA256 = "2da18113ce528b848aaa024e8d316fd0b2fd18a96a248cafe3f50353a0d440c4"
FFTW_MD5 = "8ccbf6a5ea78a16dbc3e1306e234cc5c"
NSTEPS = 2000


def physical_cores():
    """docker/sample.py physical_cores(): distinct cores among the usable CPUs (lscpu)."""
    cpus = os.sched_getaffinity(0)
    try:
        text = subprocess.check_output(["lscpu", "-p=CPU,CORE"], text=True)
        core = dict(line.split(",") for line in text.splitlines() if not line.startswith("#"))
        return len({core[str(cpu)] for cpu in cpus}) or len(cpus)
    except (OSError, subprocess.SubprocessError, KeyError, ValueError):
        return len(cpus)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()

    if sha256(TPR) != TPR_SHA256:
        raise SystemExit(f"{TPR} differs from the campaign input")
    if hashlib.md5(FFTW.read_bytes()).hexdigest() != FFTW_MD5:
        raise SystemExit(f"{FFTW} differs from the campaign tarball")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    build = Path("/tmp/gromacs-baseline-build")
    shutil.rmtree(build, ignore_errors=True)
    cpus = len(os.sched_getaffinity(0))
    threads = args.threads or physical_cores()
    # GMX_USE_RDTSCP=OFF: Docker Desktop's VM on this Mac hides RDTSCP, so GROMACS's default (ON) dies with
    # SIGILL at mdrun start; the same switch is added to every session build (overrides/live_gromacs.py)
    options = {"GMX_BUILD_OWN_FFTW": "ON", "CMAKE_C_COMPILER": "clang", "CMAKE_CXX_COMPILER": "clang++",
               "GMX_USE_RDTSCP": "OFF",
               "GMX_BUILD_OWN_FFTW_URL": str(FFTW), "GMX_BUILD_OWN_FFTW_MD5": FFTW_MD5}
    configure = ["cmake", "-S", str(SOURCE), "-B", str(build), "-G", "Unix Makefiles",
                 *(f"-D{key}={value}" for key, value in options.items())]
    compile_command = ["cmake", "--build", str(build), "--target", "gmx", "-j", str(cpus)]
    bench_args = ["-ntmpi", "1", "-ntomp", str(threads), "-pin", "on", "-nb", "cpu", "-pme", "cpu",
                  "-bonded", "cpu", "-update", "cpu", "-nsteps", str(NSTEPS), "-resethway", "-notunepme",
                  "-noconfout", "-g", "md.log"]
    record = {"name": "official-clang", "mode": "baseline", "toolchain": "clang", "device": args.device,
              "job_id": None, "node": platform.node(), "config": {}, "cmake_options": options,
              "configure_command": configure, "build_command": compile_command, "source": str(SOURCE),
              "tpr": str(TPR), "tpr_sha256": TPR_SHA256, "threads": threads, "status": "running"}
    write_json(output / "build.json", record)
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    model = next((l.split(":", 1)[1].strip() for l in lscpu.splitlines() if l.startswith("Model name")), "")
    write_json(output / "system.json", {
        "node": platform.node(), "arch": platform.machine(), "cpus": cpus, "cpu_model": model,
        "physical_cores": physical_cores(), "gpu": "",
        "clang": subprocess.run(["clang++", "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "gcc": (subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines() or [""])[0],
        "environment": "Docker Desktop on macOS (Linux VM), GROMACS CPU active-sampling image"})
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
        record["benchmark_command"] = [str(binary), "mdrun", "-s", str(TPR), *bench_args]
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
            if not re.search(r"^GPU support:\s+disabled", text, re.M):
                raise RuntimeError(f"expected a CPU-only build; see {directory / 'md.log'}")
            (directory / "ener.edr").unlink(missing_ok=True)
            runs.append({"kind": kind, "index": number, "value": float(line.split()[1]),
                         "process_s": round(time.perf_counter() - start, 3)})
            print(f"   {kind} {number}: {runs[-1]['value']} ns/day", flush=True)
        measured = [run["value"] for run in runs if run["kind"] == "measured"]
        write_json(output / "benchmark.json", {
            "metric": "ns_per_day", "unit": "ns/day", "higher_is_better": True, "aggregate": "mean",
            "mean": statistics.mean(measured), "std": statistics.stdev(measured), "n_runs": 3, "warmup_runs": 1,
            "nsteps": NSTEPS, "threads": threads, "runs": runs})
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


if __name__ == "__main__":
    raise SystemExit(main())
