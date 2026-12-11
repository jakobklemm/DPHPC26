#!/usr/bin/env python3
"""MILC su3_rhmd_hisq baselines: the official (documented) build and LLM-proposed builds, measured exactly like
the campaign and active-sampling runs.

    python3 baselines/milc_baseline.py --name gb10 --output-root <dir> \
        official llm_baseline/GPT_6.2_Medium/milc/nvidia-gb10.json

Each VARIANT is `official` or an llm_baseline JSON ({"config": {<MILC Makefile variable>: value}}), optionally with
the suffix `@single`: the same build with PRECISION=1 (single precision), the precision of the fastest tuned builds,
for a same-precision comparison (`official-single` = `official@single`).

Build: MILC's own Makefile, as its docs and the LLM configs describe it: a fresh copy of the MILC source,
`cd ks_imp_rhmc && cp ../Makefile . && make -j 1 su3_rhmd_hisq VAR=value ...` (the official
compile_su3_rhmd_hisq_quda.sh also runs `make -j 1`). `official` = the documented single-GPU build of
baselines/milc.json (clang toolchain): WANTQUDA, all WANT_*_GPU, WANT_MIXED_PRECISION_GPU=2, PRECISION=2, MPP=false,
OMP=true, every other variable at the Makefile default; on CPU only COMPILER=gnu MY_CC=clang MY_CXX=clang++.
With QUDA (WANTQUDA=true) QUDA is built once per job and shared by all variants: the documented options plus the
switches clang needs for CUDA, QUDA's defaults for everything else (baselines/milc.json). An LLM config's
QUDA_GPU_ARCH (not a Makefile variable) selects the GPU architecture; otherwise it is read from nvidia-smi.

Added to every build, none of them changes the generated code:
- CUDA_HOME/QUDA_HOME/CUDA_COMP/CUDA_NVML/CUDA_MATH: where CUDA and QUDA are on this machine (the Makefile
  defaults to /usr/local/cuda; CUDA_COMP/CUDA_NVML point to the toolkit's stubs for -lcuda/-lnvidia-ml).
- -DPRTIME in CTIME when a config sets CTIME without it: MILC prints the trajectory time (the metric of every
  campaign run, "Aggregate time to do one trajectory") only with PRTIME; the Makefile default CTIME has it.
- LD="<clang> -Wl,--as-needed" when COMPILER=gnu, OMP=true and clang links the program (Linux): the gnu settings
  link gcc's OpenMP library (-lgomp) next to clang's (libomp, -fopenmp). With both loaded and the benchmark's
  OMP_PLACES=cores OMP_PROC_BIND=close, libgomp pins the process to one core when it loads and every OpenMP thread
  then runs on that core. --as-needed (Ubuntu gcc's default) drops libgomp, which nothing calls; the build check
  rejects a binary that still loads two OpenMP libraries.
- QUDA_BUILD_ALL_TESTS=OFF: QUDA's test programs are not used and do not change libquda (the campaigns do the same).
- COMPILER=amdclang without AMD's clang installed: `amdclang`/`amdclang++` point to the clang on PATH.
Note: MILC's libraries (libraries/Make_vanilla: su3, complex) use the compiler of the COMPILER family (gcc for
gnu), not MY_CC; the Makefile says so ("PLEASE CHECK COMPILERS") and build.json records it (library_compiler).

Benchmark (as ml/live_milc.py): thermalized 16^4 lattice on GPU (8^4 on CPU), one trajectory of 10 MD steps per run,
1 warmup run (QUDA autotuning) + 3 measured runs on GPU, 5 measured runs on CPU, OpenMP threads = physical cores
of the job when OMP=true (else 1). Performance = 1 / mean trajectory seconds (trajectories/s).

Inputs from the environment (set by the Docker images and baselines/milc_slurm.sbatch): MILC_SRC and QUDA_SRC
(git checkouts), MILC_DATA (lattice.l16161616 / lattice.l8888), CPM_SOURCE_CACHE (QUDA's downloads, offline builds),
CUDA_HOME (or nvcc on PATH), clang/clang++ on PATH.

Output per variant: <output-root>/milc_<label>_<name>/<UTC time>/ with build.json, benchmark.json (same schema as
the campaign runs), build.log, benchmark.log, tunecache.tsv; QUDA's build log in quda-build.log next to them.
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

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "milc" / "inputs_bench.template"
DOCUMENTED = json.loads((REPO / "baselines" / "milc.json").read_text())
SUBDIR, TARGET = "ks_imp_rhmc", "su3_rhmd_hisq"
PARAMETERS = Path(SUBDIR) / "test" / "rationals.sample.su3_rhmc_hisq"
STEPS = 10
LATTICE = {"cpu": 8, "cuda": 16}
WARMUP = {"cpu": 0, "cuda": 1}
REPETITIONS = {"cpu": 5, "cuda": 3}  # measured runs per build, as in the campaigns (ml/live_milc.py)


def log_print(*args):
    print(*args, flush=True)


def run_logged(command, log, **kwargs):
    log.write(f"+ {shlex.join(str(c) for c in command)}\n")
    log.flush()
    subprocess.run([str(c) for c in command], stdout=log, stderr=subprocess.STDOUT, check=True, **kwargs)


def make_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def official_variables(device):
    if device == "cpu":
        return {"COMPILER": "gnu", "MY_CC": "clang", "MY_CXX": "clang++"}
    documented = DOCUMENTED["toolchains"]["nvcc"]["milc_make"]
    make = {name: setting for name, setting in documented.items() if "{" not in setting}  # minus CUDA/QUDA paths
    return make | DOCUMENTED["toolchains"]["clang"]["milc_make_extra"]


def load_variant(spec):
    """(label, Makefile variables or None for the official build, GPU architecture or None, source description,
    single precision?). The suffix @single sets PRECISION=1 on top of the variant."""
    base, _, suffix = spec.partition("@")
    if suffix not in ("", "single"):
        raise SystemExit(f"unknown variant suffix @{suffix} (only @single)")
    if base == "official-single":
        base, suffix = "official", "single"
    single = suffix == "single"
    if base == "official":
        if single:
            return "official-single-clang", None, None, "official build with PRECISION=1 (single)", True
        return "official-clang", None, None, "baselines/milc.json (documented build, clang toolchain)", False
    label, make, arch, source = load_config(base)
    if single:
        label, source = f"{label}-single", f"{source} with PRECISION=1 (single)"
    return label, make, arch, source, single


def load_config(spec):
    path = Path(spec)
    data = json.loads(path.read_text())
    config = data.get("config", data)
    make = {name: make_value(setting) for name, setting in config.items()}
    arch = make.pop("QUDA_GPU_ARCH", None)
    label = re.sub(r"[^0-9a-z]+", "-", path.resolve().parent.parent.name.lower()).strip("-") or "llm"
    try:
        source = str(path.resolve().relative_to(REPO))
    except ValueError:
        source = str(path)
    return label, make, arch, source


def physical_cores():
    """Physical cores among the usable CPUs (the campaigns' OpenMP thread count; as docker/sample.py)."""
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        text = subprocess.check_output(["lscpu", "-p=CPU,CORE"], text=True)
        core = dict(line.split(",") for line in text.splitlines() if not line.startswith("#"))
        return len({core[str(cpu)] for cpu in os.sched_getaffinity(0)}) or usable
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, AttributeError):
        return usable


def cuda_toolkit():
    for variable in ("CUDAToolkit_ROOT", "CUDA_HOME", "CUDA_PATH"):
        if root := os.environ.get(variable):
            if (Path(root) / "bin" / "nvcc").is_file():
                return Path(root).resolve()
    if nvcc := shutil.which("nvcc"):
        return Path(nvcc).resolve().parent.parent
    raise SystemExit("CUDA toolkit not found: set CUDA_HOME or put nvcc on PATH")


def cuda_version(toolkit):
    text = subprocess.check_output([toolkit / "bin" / "nvcc", "--version"], text=True)
    match = re.search(r"release (\d+)\.(\d+)", text)
    return (int(match[1]), int(match[2])), text.strip().splitlines()[-1]


def detected_arch():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True)
    major, minor = text.splitlines()[0].strip().split(".")
    return f"sm_{major}{minor}"


def host_info(device):
    info = {"hostname": platform.node(), "machine": platform.machine(), "physical_cores": physical_cores()}
    try:
        lscpu = subprocess.check_output(["lscpu"], text=True)
        if match := re.search(r"^Model name:\s*(.+)$", lscpu, re.M):
            info["cpu"] = match[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    if device == "cuda":
        info["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"], text=True).strip()
    return info


def cache_values(build):
    values = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if match := re.match(r"([A-Za-z_0-9]+):([A-Z]+)=(.*)", line):
            values[match[1]] = match[3]
    return values


def build_quda(arch, work, workers, log):
    toolkit = cuda_toolkit()
    clang = shutil.which("clang++")
    if not clang:
        raise SystemExit("clang++ not on PATH")
    version, version_line = cuda_version(toolkit)
    host = "aarch64" if platform.machine() in ("aarch64", "arm64") else "x86_64"
    documented = {"CMAKE_BUILD_TYPE": "RELEASE", "QUDA_GPU_ARCH": arch, "QUDA_DIRAC_DEFAULT_OFF": "ON",
                  "QUDA_DIRAC_STAGGERED": "ON"}
    clang_switches = {"CMAKE_C_COMPILER": "clang", "CMAKE_CXX_COMPILER": "clang++", "CMAKE_CUDA_COMPILER": clang,
                      "CMAKE_CUDA_FLAGS": f"--cuda-gpu-arch={arch} --cuda-path={toolkit} --no-offload-new-driver "
                                          "-Wno-unknown-cuda-version",
                      "CMAKE_CUDA_FLAGS_RELEASE": DOCUMENTED["toolchains"]["clang"]["quda_cuda_release"][host],
                      # QUDA reads clang's version (22) as a CUDA version: pin what it picks with nvcc and this CUDA.
                      "QUDA_VECTORIZE_SINGLE": "OFF", "LDG256": "ON" if version >= (12, 9) else "OFF"}
    practical = {"QUDA_BUILD_ALL_TESTS": "OFF", "CUDAToolkit_ROOT": str(toolkit)}
    if cpm := os.environ.get("CPM_SOURCE_CACHE"):
        practical["CPM_SOURCE_CACHE"] = cpm
    source = Path(os.environ["QUDA_SRC"]).resolve()
    build, install = work / "quda-build", work / "quda-install"
    shutil.rmtree(build, ignore_errors=True)
    shutil.rmtree(install, ignore_errors=True)
    options = documented | clang_switches | practical
    configure = ["cmake", "-G", "Ninja", "-S", source, "-B", build,
                 *[f"-D{name}={setting}" for name, setting in options.items()], f"-DCMAKE_INSTALL_PREFIX={install}"]
    start = time.perf_counter()
    run_logged(configure, log)
    run_logged(["cmake", "--build", build, "-j", workers], log)
    cache = cache_values(build)
    problems = [f"{name}={setting} but CMake has {cache.get(name)}" for name, setting in
                (documented | {k: clang_switches[k] for k in ("QUDA_VECTORIZE_SINGLE", "LDG256")}).items()
                if cache.get(name) != setting]
    commands = subprocess.check_output(["ninja", "-C", build, "-t", "commands", "quda"], text=True).splitlines()
    cuda = [c for c in commands if " -x cuda " in c and " -c " in c]
    if not cuda or not all(f"--cuda-gpu-arch={arch}" in c for c in cuda):
        problems.append("CUDA compile commands without --cuda-gpu-arch=" + arch)
    if problems:
        raise RuntimeError("QUDA options did not take effect: " + "; ".join(problems))
    run_logged(["cmake", "--install", build], log)
    library = next(install.rglob("libquda.so"))
    if library.parent != install / "lib":   # the Makefile links $(QUDA_HOME)/lib
        (install / "lib").symlink_to(library.parent)
    info = {"commit": git_head(source), "gpu_arch": arch, "cuda": version_line, "cuda_home": str(toolkit),
            "clang": subprocess.check_output([clang, "--version"], text=True).splitlines()[0],
            "cmake": subprocess.check_output(["cmake", "--version"], text=True).splitlines()[0],
            "documented_options": documented, "clang_switches": clang_switches, "not_documented": practical,
            "configure_command": [str(c) for c in configure], "build_time_seconds": time.perf_counter() - start,
            "compile_commands_checked": len(cuda), "sample_cuda_compile_command": cuda[0],
            # every QUDA option as configured, i.e. the defaults QUDA picked for this GPU and toolkit
            "quda_cache": {k: v for k, v in sorted(cache.items()) if k.startswith("QUDA_") or k == "LDG256"}}
    shutil.rmtree(build)
    return install, toolkit, info


def git_head(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def parse_run(text, device):
    """The same values as ml/live_milc.py parse_run."""
    seconds = re.search(r"^Aggregate time to do one trajectory\s+([\d.eE+-]+)", text, re.M)
    total = re.search(r"^Time = ([\d.eE+-]+) seconds", text, re.M)
    plaq = re.findall(r"^PLAQ:\s+(\S+)\s+(\S+)", text, re.M)
    if not (seconds and total and plaq and "RUNNING COMPLETED" in text):
        raise RuntimeError("could not parse MILC output (trajectory time needs -DPRTIME)")
    if "NOT converged" in text:
        raise RuntimeError("the CG solver did not converge")
    if device == "cuda":  # MILC's total_iters stays 0 with QUDA solvers; CONGRAD5 lines need -DCGTIME
        lines = re.findall(r"^CONGRAD5: .* iters = (\d+)", text, re.M)
        iters = sum(int(n) for n in lines) if lines else None
    else:
        match = re.search(r"^total_iters = (\d+)", text, re.M)
        iters = int(match[1]) if match else None
    return float(seconds[1]), float(total[1]), iters, [float(x) for x in plaq[-1]]


def compiler_aliases(make, work):
    """COMPILER=amdclang makes MILC's library Makefile (libraries/Make_vanilla) call `amdclang`: AMD's build of LLVM
    clang (ROCm), whatever MY_CC says. Where it is not installed, the name points to the clang on PATH (the compiler
    MY_CC names in these configs)."""
    aliases = {}
    folder = work / "compiler-aliases"
    found = shutil.which("amdclang")   # an earlier variant of this job may have put the aliases on PATH already
    if make.get("COMPILER") == "amdclang" and (not found or Path(found).resolve().parent == folder.resolve()):
        folder.mkdir(parents=True, exist_ok=True)
        for name, target in (("amdclang", "clang"), ("amdclang++", "clang++")):
            path = shutil.which(target)
            if not path:
                raise RuntimeError(f"{target} not on PATH")
            wrapper = folder / name   # a script, not a symlink: the driver mode follows the name it is run as
            wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(path)} \"$@\"\n")
            wrapper.chmod(0o755)
            aliases[name] = path
        if str(folder) not in os.environ["PATH"].split(os.pathsep):
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
    return aliases


def build_milc(make, work, workers, log):
    source = work / "milc"
    shutil.rmtree(source, ignore_errors=True)
    source.mkdir(parents=True)
    archive = subprocess.check_output(["git", "-C", os.environ["MILC_SRC"], "archive", "--format=tar", "HEAD"])
    subprocess.run(["tar", "-x", "-C", source], input=archive, check=True)   # fresh sources, nothing built
    app = source / SUBDIR
    shutil.copy(source / "Makefile", app / "Makefile")
    command = ["make", "-j", "1", TARGET, *[f"{name}={setting}" for name, setting in make.items()]]
    start = time.perf_counter()
    run_logged(command, log, cwd=app)
    return app, command, time.perf_counter() - start


def verify_milc(app, make, device, quda_install, log_text, record):
    binary = (app / TARGET).resolve(strict=True)
    compiles = [line for line in log_text.splitlines() if " -c " in line and "control.c" in line]
    if not compiles:
        raise RuntimeError("no compile command for control.c in build.log")
    words = compiles[0].split()
    problems = [f"OPT flag {flag} missing" for flag in shlex.split(make.get("OPT", "")) if flag not in words]
    if (device == "cuda") != ("-DHAVE_QUDA" in words):
        problems.append("-DHAVE_QUDA should be " + ("on" if device == "cuda" else "off"))
    if (make.get("OMP") == "true") != ("-fopenmp" in words):
        problems.append("-fopenmp should be " + ("on" if make.get("OMP") == "true" else "off"))
    linked = subprocess.check_output([*(["otool", "-L"] if sys.platform == "darwin" else ["ldd"]), str(binary)],
                                     text=True)
    if device == "cuda" and str(quda_install) not in linked:
        problems.append("binary does not use this job's libquda.so")
    libraries = re.findall(r"^\s*(\S+) =>", linked, re.M)
    openmp = sorted({name.split(".so")[0] for name in libraries
                     if name.startswith(("libgomp.", "libomp.", "libiomp5."))})
    if len(openmp) > 1:
        problems.append(f"two OpenMP libraries loaded ({', '.join(openmp)}): every OpenMP thread would share one core")
    if problems:
        raise RuntimeError("build check failed: " + "; ".join(problems))
    record.update(sample_compile_command=compiles[0],
                  binary={"name": binary.name, "size_bytes": binary.stat().st_size, "libraries": libraries})
    return binary


def benchmark(binary, make, device, work, output, record):
    run = work / "run"
    shutil.rmtree(run, ignore_errors=True)
    run.mkdir(parents=True)
    source = Path(os.environ["MILC_SRC"]).resolve()
    lattice = LATTICE[device]
    lattice_file = Path(os.environ["MILC_DATA"]).resolve() / ("lattice.l" + str(lattice) * 4)
    (run / "rationals").symlink_to(source / PARAMETERS)
    (run / "lattice").symlink_to(lattice_file.resolve(strict=True))
    inputs = TEMPLATE.read_text().replace(f"/opt/src/milc/{PARAMETERS.as_posix()}", "rationals")
    inputs = re.sub(r"^(n[xyzt]) 8$", rf"\g<1> {lattice}", inputs, flags=re.M)
    for key, setting in {"@WARMS@": "0", "@STEPS@": str(STEPS), "@SAVE@": "forget",
                         "@LOAD@": "reload_serial lattice"}.items():
        inputs = inputs.replace(key, setting)
    (run / "bench.in").write_text(inputs)
    threads = physical_cores() if make.get("OMP") == "true" else 1
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_PLACES": "cores", "OMP_PROC_BIND": "close"}
    if device == "cuda":
        (run / "tune").mkdir()
        env.update(QUDA_RESOURCE_PATH=str(run / "tune"), QUDA_PROFILE_OUTPUT_BASE=str(run / "tune" / "profile"))
    command = [str(binary), "bench.in"]
    record.update(benchmark_command=command, threads=threads, lattice_file=str(lattice_file))
    samples, totals, iterations, plaquettes, warm = [], [], [], [], []
    start = time.perf_counter()
    with (output / "benchmark.log").open("w") as log:
        for index in range(WARMUP[device] + REPETITIONS[device]):
            done = subprocess.run(command, cwd=run, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace")
            log.write(f"### {'warmup' if index < WARMUP[device] else 'measured'} {index}\n{done.stdout}")
            log.flush()
            if done.returncode:
                raise RuntimeError(f"su3_rhmd_hisq exited {done.returncode}; see benchmark.log")
            seconds, total, iters, plaq = parse_run(done.stdout, device)
            if index < WARMUP[device]:
                warm.append(seconds)
                continue
            samples.append(seconds)
            totals.append(total)
            iterations.append(iters)
            plaquettes.append(plaq)
    if device == "cuda":
        tunecache = run / "tune" / "tunecache.tsv"
        if not tunecache.is_file():   # QUDA autotunes every kernel it runs: no cache = no GPU run
            raise RuntimeError("QUDA wrote no tunecache.tsv: the solver did not run on the GPU")
        shutil.copyfile(tunecache, output / "tunecache.tsv")
    mean = statistics.mean(samples)
    result = {"backends": device.upper(), "n_threads": threads, "steps": STEPS, "lattice": f"{lattice}^4",
              "samples_trajectory_seconds": samples, "samples_total_seconds": totals, "cg_iterations": iterations,
              "plaquettes": plaquettes, "avg_trajectory_seconds": mean,
              "stddev_trajectory_seconds": statistics.stdev(samples) if len(samples) > 1 else 0.0,
              "avg_trajectories_per_second": 1 / mean}
    if warm:
        result["warmup_trajectory_seconds"] = warm
    record["benchmark_wall_seconds"] = time.perf_counter() - start
    (output / "benchmark.json").write_text(json.dumps([result], indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variants", nargs="+", help="'official' or an llm_baseline JSON file")
    parser.add_argument("--name", required=True, help="hardware name in the result folders, e.g. gb10, 2080ti")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="device of the 'official' variant (LLM configs: WANTQUDA decides)")
    parser.add_argument("--output-root", type=Path, default=REPO / "baselines" / "results" / "milc")
    parser.add_argument("--work", type=Path, default=Path("/tmp") / f"milc-baseline-{os.getpid()}")
    parser.add_argument("--workers", type=int, default=None, help="compile jobs for QUDA (default: all CPUs)")
    args = parser.parse_args()

    for variable in ("MILC_SRC", "MILC_DATA"):
        if not os.environ.get(variable):
            raise SystemExit(f"{variable} is not set")
    workers = args.workers or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
    variants = []
    for spec in args.variants:
        label, make, arch, source, single = load_variant(spec)
        if make is None:
            make = official_variables(args.device)
        if single:
            make = make | {"PRECISION": "1"}
        device = "cuda" if make.get("WANTQUDA", "false").lower() == "true" else "cpu"
        variants.append((label, make, arch, source, device))
    args.work.mkdir(parents=True, exist_ok=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    quda = None
    if any(device == "cuda" for *_, device in variants):
        archs = {arch for *_, arch, _, device in variants if device == "cuda" and arch}
        if len(archs) > 1:
            raise SystemExit(f"variants ask for different GPU architectures: {sorted(archs)}")
        arch = archs.pop() if archs else detected_arch()
        log_print(f"=== QUDA ({arch}), shared by the GPU variants ===")
        quda_log = args.output_root / f"quda-build_{args.name}_{stamp}.log"
        try:
            with quda_log.open("w") as log:
                quda = build_quda(arch, args.work, workers, log)
        except (OSError, subprocess.SubprocessError, RuntimeError, StopIteration) as error:
            quda = error
            log_print(f"QUDA build failed: {error}; see {quda_log}")

    failed = 0
    summary = []
    for label, make, arch, source, device in variants:
        output = args.output_root / f"milc_{label}_{args.name}" / stamp
        output.mkdir(parents=True)
        log_print(f"=== {label} on {args.name} ({device}) -> {output} ===")
        make = dict(make)
        added = {}
        if "CTIME" in make and "-DPRTIME" not in make["CTIME"].split():
            make["CTIME"] = f"{make['CTIME']} -DPRTIME".strip()
            added["CTIME"] = "-DPRTIME (prints the trajectory time; no code change)"
        linker = make.get("MY_CXX" if device == "cuda" else "MY_CC", "")   # the Makefile's LD: CXX with QUDA, else CC
        if (make.get("OMP") == "true" and make.get("COMPILER", "gnu") == "gnu" and "clang" in linker
                and "LD" not in make and sys.platform.startswith("linux")):
            make["LD"] = f"{linker} -Wl,--as-needed"
            added["LD"] = ("-Wl,--as-needed: drops gcc's OpenMP library (-lgomp of the gnu settings), which would load "
                           "next to clang's libomp and pin every OpenMP thread to one core; no code change")
        record = {"run_id": f"milc_{label}_{args.name}_{stamp}", "variant": label, "config_source": source,
                  "device": device, "hardware_name": args.name, "status": "running",
                  "makefile_variables": dict(make), "added_for_measurement": added,
                  "source_git": {"milc": git_head(os.environ["MILC_SRC"])}, "host": host_info(device)}
        save = lambda: (output / "build.json").write_text(json.dumps(record, indent=2) + "\n")
        try:
            if device == "cuda":
                if not isinstance(quda, tuple):
                    raise RuntimeError(f"QUDA build failed: {quda}")
                install, toolkit, info = quda
                record["quda"] = info
                record["source_git"]["quda"] = info["commit"]
                stubs = toolkit / "lib64" / "stubs"
                make |= {"CUDA_HOME": str(toolkit), "QUDA_HOME": str(install), "CUDA_MATH": str(toolkit),
                         "CUDA_COMP": str(stubs), "CUDA_NVML": str(stubs)}
                if arch and arch != info["gpu_arch"]:
                    raise RuntimeError(f"config asks for {arch}, QUDA was built for {info['gpu_arch']}")
            record["make_command_variables"] = make
            if aliases := compiler_aliases(make, args.work):
                record["compiler_aliases"] = aliases
            record["compiler"] = subprocess.check_output(
                [make.get("MY_CC", "gcc").split()[0], "--version"], text=True).splitlines()[0]
            save()
            with (output / "build.log").open("w") as log:
                app, command, seconds = build_milc(make, args.work, workers, log)
            record.update(build_command=command, build_directory=SUBDIR, build_time_seconds=seconds)
            build_text = (output / "build.log").read_text(errors="replace")
            # libraries/Make_vanilla compiles MILC's su3/complex libraries with the COMPILER family's own compiler
            if match := re.search(r"Libraries: (\S+)\. Application: (\S+)", build_text):
                library_cc = match[1]
                record["library_compiler"] = {"name": library_cc, "version": subprocess.check_output(
                    [library_cc, "--version"], text=True).splitlines()[0]}
            binary = verify_milc(app, make, device, install if device == "cuda" else None, build_text, record)
            save()
            result = benchmark(binary, make, device, args.work, output, record)
            record.update(status="completed", performance=result["avg_trajectories_per_second"],
                          unit="trajectories/s")
            summary.append(f"{label:16s} {result['avg_trajectories_per_second']:.4f} trajectories/s "
                           f"({result['avg_trajectory_seconds']:.2f} s/trajectory, samples "
                           f"{', '.join(f'{s:.2f}' for s in result['samples_trajectory_seconds'])})")
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, StopIteration) as error:
            failed += 1
            record.update(status="failed", error=str(error))
            summary.append(f"{label:16s} FAILED: {error}")
            log_print(f"FAILED: {error}")
        finally:
            save()
    shutil.rmtree(args.work, ignore_errors=True)
    log_print(f"=== Summary ({args.name}) ===")
    for line in summary:
        log_print(line)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
