#!/usr/bin/env python3
"""Build one MILC + QUDA configuration for an NVIDIA GPU, prove its flags took effect, benchmark it.

GPU version of milc_bench-profile.py (whose checks, code hash and output parser it reuses).
clang compiles everything: MILC (C), QUDA host code (C++) and QUDA's CUDA kernels (clang as CUDA
compiler, so `cuda_flags` reach the GPU code). The catalog's CPU compiler flags go to MILC only;
QUDA host code is always -O3.

QUDA builds take ~30 min on 2 cores, MILC builds ~20 s. Every configuration builds QUDA and MILC
from scratch; QUDA is installed into QUDA_CACHE/<key> (key = QUDA options, CUDA flags, QUDA commit,
toolchain). QUDA_REUSE=1 instead reuses a complete install with the same key, for configurations
that differ only in MILC options (build.json records `quda.reused`); the sweep's MILC-only entries
were measured that way, with the baseline's QUDA build.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("milc_cpu_profile", ROOT / "milc_bench-profile.py")
cpu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cpu)
SRC, DATA, LLVM_BIN, SUBDIR, TARGET = cpu.SRC, cpu.DATA, cpu.LLVM_BIN, cpu.SUBDIR, cpu.TARGET
QUDA_SRC = os.environ.get("QUDA_SRC", "/opt/src/quda")
QUDA_CACHE = Path(os.environ.get("QUDA_CACHE", "/tmp/quda-cache"))
QUDA_REUSE = os.environ.get("QUDA_REUSE", "0") == "1"   # default: fresh QUDA build every configuration
# Toolchain workarounds added to every CUDA compile (e.g. CCCL defines for CUDA 13 headers); empty on the 1080 Ti.
QUDA_CUDA_EXTRA = os.environ.get("QUDA_CUDA_EXTRA", "").strip()
CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")
# What su3_rhmd_hisq needs from QUDA (staggered operators + MILC interface); the same in every build.
QUDA_FIXED = {"CMAKE_BUILD_TYPE": "RELEASE", "QUDA_TARGET_TYPE": "CUDA", "QUDA_DIRAC_DEFAULT_OFF": "ON",
              "QUDA_DIRAC_STAGGERED": "ON", "QUDA_INTERFACE_MILC": "ON", "QUDA_INTERFACE_QDP": "OFF",
              "QUDA_BUILD_ALL_TESTS": "OFF", "QUDA_MPI": "OFF", "QUDA_QMP": "OFF",
              "QUDA_BUILD_SHAREDLIB": "ON", "QUDA_DOWNLOAD_CCCL": "ON", "QUDA_DOWNLOAD_EIGEN": "ON",
              "CMAKE_C_COMPILER": "clang", "CMAKE_CXX_COMPILER": "clang++", "CMAKE_CUDA_COMPILER": "clang++",
              "CMAKE_C_FLAGS_RELEASE": "-O3", "CMAKE_CXX_FLAGS_RELEASE": "-O3"}


def git_head(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def toolchain():
    lines = lambda cmd: subprocess.check_output(cmd, text=True).splitlines()
    return {"clang": lines(["clang++", "--version"])[0], "cmake": lines(["cmake", "--version"])[0],
            "cuda_home": CUDA_HOME, "cuda": lines([f"{CUDA_HOME}/bin/nvcc", "--version"])[-1]}


def quda_key(quda, cuda_flags, tools):
    identity = {"quda": quda, "cuda_flags": cuda_flags, "fixed": QUDA_FIXED, "commit": git_head(QUDA_SRC),
                "toolchain": tools}
    if QUDA_CUDA_EXTRA:   # absent when empty: keys of existing builds stay valid
        identity["cuda_extra"] = QUDA_CUDA_EXTRA
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]


def cache_values(build):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        match = re.match(r"([A-Za-z_0-9]+):([A-Z]+)=(.*)", line)
        if match:
            cache[match[1]] = match[3]
    return cache


def build_quda(quda, cuda_flags, arch, build, workers, log, record):
    """Build QUDA from scratch into the cache (or, with QUDA_REUSE=1, reuse a cached install of the same build)."""
    tools = toolchain()
    key = quda_key(quda, cuda_flags, tools)
    QUDA_CACHE.mkdir(parents=True, exist_ok=True)
    target = QUDA_CACHE / key
    info = {"key": key, "options": quda, "cuda_flags": cuda_flags, "install": str(target / "install")}
    if QUDA_CUDA_EXTRA:
        info["cuda_extra"] = QUDA_CUDA_EXTRA
    if QUDA_REUSE and (target / "quda-build.json").exists():   # complete install of the same QUDA build
        built = json.loads((target / "quda-build.json").read_text())
        record["quda"] = info | {"reused": True, "build_time_seconds": built["build_time_seconds"],
                                 "built_in_run": built.get("run_id"), "compile_commands_checked":
                                 built.get("compile_commands_checked")}
        with log.open("a") as out:
            out.write(f"# reusing QUDA build {key} from run {built.get('run_id')}\n")
        return target / "install"
    qbuild = build / "quda"
    if qbuild.exists():
        shutil.rmtree(qbuild)
    # Installed in place (CMake/CCCL configs keep absolute paths); quda-build.json is written last and
    # marks the install complete, so a half-built QUDA is never reused.
    if target.exists():
        shutil.rmtree(target)
    tail = " ".join(cuda_flags)
    configure = [
        "cmake", "-G", "Ninja", "-S", QUDA_SRC, "-B", str(qbuild),
        *[f"-D{n}={v}" for n, v in (QUDA_FIXED | quda).items()],
        f"-DCUDAToolkit_ROOT={CUDA_HOME}",
        # clang as CUDA compiler: arch + CUDA path for CMake's compiler check, then our GPU flags.
        f"-DCMAKE_CUDA_FLAGS=--cuda-gpu-arch={arch} --cuda-path={CUDA_HOME} --no-offload-new-driver "
        "-Wno-unknown-cuda-version" + (f" {QUDA_CUDA_EXTRA}" if QUDA_CUDA_EXTRA else ""),
        # Replaces QUDA's nvcc-style default (-O3 -Xcompiler ...), which clang does not understand.
        f"-DCMAKE_CUDA_FLAGS_RELEASE={tail}",
        f"-DCMAKE_INSTALL_PREFIX={target / 'install'}",
        *([f"-DCPM_SOURCE_CACHE={os.environ['CPM_SOURCE_CACHE']}"] if os.environ.get("CPM_SOURCE_CACHE") else [])]
    command = ["cmake", "--build", str(qbuild), "-j", str(workers)]
    info.update(reused=False, configure_command=configure, build_command=command)
    record["quda"] = info
    start = time.monotonic()
    cpu.run_logged(configure, log)
    cpu.run_logged(command, log)
    info["build_time_seconds"] = round(time.monotonic() - start, 3)
    # The options must be in the cache, and every CUDA compile must carry our GPU flags.
    cache = cache_values(qbuild)
    problems = [f"{n}={v} but CMake has {cache.get(n)}" for n, v in quda.items() if cache.get(n) != v]
    text = subprocess.check_output(["ninja", "-C", str(qbuild), "-t", "commands", "quda"], text=True)
    cuda = [c for c in text.splitlines() if " -x cuda " in c and " -c " in c]
    if not cuda:
        problems.append("no CUDA compile commands found")
    for c in cuda:
        if f"--cuda-gpu-arch={arch}" not in c or f" {tail} " not in f" {c} ":
            problems.append("GPU flags missing in: " + c[-300:])
            break
    info["compile_commands_checked"] = len(cuda)
    info["sample_cuda_compile_command"] = cuda[0] if cuda else None
    if problems:
        raise RuntimeError("QUDA flags did not take effect: " + "; ".join(problems))
    cpu.run_logged(["cmake", "--install", str(qbuild)], log)
    shutil.rmtree(qbuild)
    (target / "quda-build.json").write_text(json.dumps({
        "run_id": record["run_id"], "build_time_seconds": info["build_time_seconds"],
        "compile_commands_checked": len(cuda), "options": quda, "cuda_flags": cuda_flags,
        "toolchain": tools, "quda_commit": git_head(QUDA_SRC)}, indent=2) + "\n")
    info["gpu_code"] = gpu_code(target / "install")
    return target / "install"


def gpu_code(install):
    """Size and md5 of libquda.so's GPU code (.nv_fatbin): equal md5 = identical GPU kernels."""
    try:   # informational only: never fails the configuration
        lib = next(install.rglob("libquda.so"))
        dump = install.parent / "nv_fatbin.bin"
        subprocess.run([f"{LLVM_BIN}/llvm-objcopy", "--dump-section", f".nv_fatbin={dump}", str(lib), "/dev/null"],
                       check=True, capture_output=True)
        data = dump.read_bytes()
        dump.unlink()
        return {"nv_fatbin_bytes": len(data), "nv_fatbin_md5": hashlib.md5(data).hexdigest()}
    except (OSError, StopIteration, subprocess.CalledProcessError) as error:
        return {"error": str(error)[:300]}


def needed_libraries(binary):
    text = subprocess.check_output([f"{LLVM_BIN}/llvm-readelf", "-d", str(binary)], text=True)
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--system-info", type=Path, required=True)
    p.add_argument("--config", required=True, help="JSON configuration")
    p.add_argument("--arch", required=True, help="e.g. sm_61")
    p.add_argument("--lattice", type=int, required=True, help="L of the L^4 lattice in MILC_DATA")
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True, help="untimed runs first (QUDA autotuning)")
    p.add_argument("--repetitions", type=int, required=True)
    args = p.parse_args()
    config = json.loads(args.config)
    cmake = config["cmake"]
    flags = [v for v in config["compiler_flags"].values() if v != "default"]
    cuda_flags = [v for v in config["cuda_flags"].values() if v != "default"]
    started = datetime.now(timezone.utc)
    output = args.results_dir.resolve() / started.strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    print(f"Run directory: {output}", flush=True)
    shutil.copy(args.system_info, output / "system.json")
    (output / "source.yml").write_text("project_name: milc\n")
    record = {"run_timestamp_utc": started.isoformat(), "run_id": output.name, "device": "cuda",
              "gpu_arch": args.arch, "cuda_compiler": "clang",
              "source_git": {"milc": git_head(SRC), "quda": git_head(QUDA_SRC)},
              "cmake": cmake, "compiler_flags": flags, "quda_options": config["quda"],
              "cuda_flags": cuda_flags, "stages": {"benchmark": "pending"},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def save():
        (output / "build.json").write_text(json.dumps(record, indent=2) + "\n")

    save()
    build = args.build_dir.resolve()
    try:
        return run(args, config, cmake, flags, cuda_flags, output, record, save, build)
    finally:
        # Without reuse nobody needs the install again: delete it (~3500 files, scratch has a file quota).
        install = record.get("quda", {}).get("install")
        if install and not QUDA_REUSE and not record["quda"].get("reused"):
            shutil.rmtree(Path(install).parent, ignore_errors=True)


def run(args, config, cmake, flags, cuda_flags, output, record, save, build):
    try:
        build.mkdir(parents=True, exist_ok=True)
        record["toolchain"] = toolchain()
        log = output / "build.log"
        install = build_quda(config["quda"], cuda_flags, args.arch, build, args.workers, log, record)
        save()
        quda_dir = next(install.rglob("QUDAConfig.cmake")).parent
        # MILC: as milc_bench-profile.py (fresh build dir, catalog flags last on every compile).
        milc = build / "milc"
        if milc.exists():
            shutil.rmtree(milc)
        tail = " ".join(flags)
        link = ["-fuse-ld=lld"]
        lto = config["compiler_flags"]["-flto"] != "-fno-lto"
        if lto:
            link.append(f"-Wl,--lto-obj-path={milc}/lto/obj")
            link += [f"-Wl,-mllvm,{o}" for f in flags for o in cpu.LTO_LINK.get(f, [])]
        (milc / "lto").mkdir(parents=True)
        configure = [
            "cmake", "-G", "Ninja", "-S", SRC, "-B", str(milc),
            *[f"-D{n}={v}" for n, v in (cpu.FIXED | cmake).items()],
            f"-DQUDA_DIR={quda_dir}", f"-DCUDAToolkit_ROOT={CUDA_HOME}",
            f"-DCMAKE_C_FLAGS_RELEASE=-DNDEBUG {tail}", f"-DCMAKE_CXX_FLAGS_RELEASE=-DNDEBUG {tail}",
            *[f"-DCMAKE_{l}_COMPILE_OBJECT=<CMAKE_{l}_COMPILER> <DEFINES> <INCLUDES> <FLAGS> "
              f"{tail} -o <OBJECT> -c <SOURCE>" for l in ("C", "CXX")],
            f"-DCMAKE_EXE_LINKER_FLAGS={' '.join(link)}"]
        command = ["cmake", "--build", str(milc), "--target", TARGET, "-j", str(args.workers)]
        record.update(configure_command=configure, build_command=command)
        save()
        start = time.monotonic()
        cpu.run_logged(configure, log)
        cpu.run_logged(command, log)
        record["build_time_seconds"] = round(time.monotonic() - start, 3)
        cpu.verify_build(milc, cmake, flags, record)
        binary = (milc / SUBDIR / TARGET).resolve(strict=True)
        needed = needed_libraries(binary)
        # libomp is linked when MILC uses OpenMP, or through libquda's link interface when QUDA_OPENMP=ON.
        if any("libomp" in n for n in needed) != (cmake["OMP"] == "ON" or config["quda"].get("QUDA_OPENMP") == "ON"):
            raise RuntimeError("flags did not take effect: OMP")
        resolved = subprocess.check_output(["ldd", str(binary)], text=True)
        if "libquda.so" not in needed or str(install) not in resolved:
            raise RuntimeError("binary does not use this build's libquda.so")
        code, objects = cpu.code_hash(milc, lto)
        record["binary"] = {"name": binary.name, "size_bytes": binary.stat().st_size, "code_sha256": code,
                            "hashed_objects": objects, "needed": needed}
        threads = args.threads if cmake["OMP"] == "ON" else 1
        work = build / "run"
        if work.exists():
            shutil.rmtree(work)
        (work / "tune").mkdir(parents=True)
        # QUDA autotunes kernel launch parameters at run time; a fresh tune cache per build, filled by the warmup.
        env = os.environ | {"OMP_NUM_THREADS": str(threads), "OMP_PLACES": "cores", "OMP_PROC_BIND": "close",
                            "QUDA_RESOURCE_PATH": str(work / "tune"),
                            "QUDA_PROFILE_OUTPUT_BASE": str(work / "tune" / "profile")}
        L = args.lattice
        inputs = (ROOT / "inputs_bench.template").read_text().replace("/opt/src/milc", SRC)
        inputs = re.sub(r"^(n[xyzt]) 8$", rf"\1 {L}", inputs, flags=re.M)
        for key, value in {"@WARMS@": "0", "@STEPS@": str(args.steps), "@SAVE@": "forget",
                           "@LOAD@": f"reload_serial {DATA}/lattice.l{L}{L}{L}{L}"}.items():
            inputs = inputs.replace(key, value)
        (work / "bench.in").write_text(inputs)
        bench = [str(binary), "bench.in"]
        record.update(benchmark_command=bench, threads=threads, lattice=f"{L}^4")
        save()
        samples, totals, iterations, plaquettes, warm = [], [], [], [], []
        start = time.monotonic()
        with (output / "benchmark.log").open("w") as out:
            for i in range(args.warmup + args.repetitions):
                done = subprocess.run(bench, cwd=work, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, errors="replace")
                out.write(f"### {'warmup' if i < args.warmup else 'measured'} {i}\n" + done.stdout)
                out.flush()
                if done.returncode:
                    raise RuntimeError(f"milc exited {done.returncode}; see benchmark.log")
                seconds, total, _, plaq = cpu.parse_run(done.stdout)
                if "Using device" not in done.stdout:
                    raise RuntimeError("QUDA did not use the GPU")
                if i < args.warmup:
                    warm.append(seconds)
                    continue
                samples.append(seconds)
                totals.append(total)
                # With QUDA, MILC's total_iters stays 0; count the solver iterations QUDA reports.
                iterations.append(sum(int(x) for x in re.findall(r"^CONGRAD5: .* iters = (\d+)", done.stdout, re.M)))
                plaquettes.append(plaq)
        shutil.copy(work / "tune" / "tunecache.tsv", output / "tunecache.tsv")
        (output / "benchmark.json").write_text(json.dumps([{
            "backends": "CUDA", "n_threads": threads, "steps": args.steps, "lattice": f"{L}^4",
            "warmup_trajectory_seconds": warm,
            "samples_trajectory_seconds": samples, "samples_total_seconds": totals,
            "cg_iterations": iterations, "plaquettes": plaquettes,
            "avg_trajectory_seconds": statistics.mean(samples),
            "stddev_trajectory_seconds": statistics.stdev(samples) if len(samples) > 1 else 0.0,
            "avg_trajectories_per_second": 1 / statistics.mean(samples),
        }], indent=2) + "\n")
        record["benchmark_wall_seconds"] = round(time.monotonic() - start, 3)
        record["stages"]["benchmark"] = record["status"] = "completed"
        save()
        print(f"Results: {output / 'benchmark.json'}", flush=True)
    except (OSError, StopIteration, subprocess.CalledProcessError, ValueError, RuntimeError) as error:
        record.update(status="failed", error=str(error))
        save()
        print(f"Failed: {error}\nLogs: {output}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
