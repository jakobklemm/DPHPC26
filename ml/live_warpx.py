"""Live WarpX active sampling with the same CPU and CUDA workload."""

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .live import write_json
from .live_clang import cuda_toolchain
from .load import REPOSITORY_ROOT
from .load_warpx import APPLICATION, CUDA_OPTIONS, HARDWARE_DETERMINED, UNIT, performance
from .validation import CLANG_CUDA_FLAGS, architecture, compiler_flags, flag_catalog, value


FIXED = {"WarpX_DIMS": "3", "WarpX_MPI": "OFF", "WarpX_OPENPMD": "OFF", "WarpX_FFT": "OFF",
         "WarpX_CCACHE": "OFF", "BUILD_TESTING": "OFF", "CMAKE_BUILD_TYPE": "Release",
         "CMAKE_C_COMPILER": "clang", "CMAKE_CXX_COMPILER": "clang++"}
# The LTO link runs the optimizer again and ignores these clang switches, so repeat them for lld.
LTO_LINK = {"-fno-vectorize": ["-vectorize-loops=false"],
            "-fno-slp-vectorize": ["-vectorize-slp=false"],
            "-fno-unroll-loops": ["-unroll-runtime=false", "-unroll-allow-partial=false",
                                  "-unroll-full-max-count=0"]}


RESULTS = "warpx"
STEPS = 20
REPETITIONS = 3
PARTICLES = 64 ** 3 * 8
INPUT = REPOSITORY_ROOT / "warpx" / "inputs_bench_3d"
CPU_BACKENDS = ("OMP", "NOACC")


def prepare(work, device, *, source=None, workers=None, threads=None):
    folder = work / "warpx"
    source = Path(source or os.environ.get("WARPX_SRC") or folder / "warpx-src").expanduser().resolve()
    amrex = Path(os.environ.get("AMREX_SRC") or folder / "amrex").expanduser().resolve()
    picsar = Path(os.environ.get("PICSAR_SRC") or folder / "picsar").expanduser().resolve()
    for name, tree in (("WarpX", source), ("AMReX", amrex)):
        if not (tree / "CMakeLists.txt").is_file():
            raise ValueError(f"{name} source tree missing: {tree}")
    if not picsar.is_dir():
        raise ValueError(f"PICSAR source tree missing: {picsar}")
    if not INPUT.is_file():
        raise ValueError(f"WarpX benchmark input missing: {INPUT}")
    context = {"source": source, "amrex": amrex, "picsar": picsar,
               "workers": workers or 4, "threads": threads or 8}
    if device == "cuda":
        context["cuda_toolchain"] = cuda_toolchain()
    return context


def workload(context):
    return ""


def sampling_space(values, device, hardware=None):
    catalog = flag_catalog(APPLICATION)
    allowed = catalog["cpu"].keys() | compiler_flags(APPLICATION).keys()
    if device == "cuda":
        if not HARDWARE_DETERMINED["CMAKE_CUDA_ARCHITECTURES"](hardware or {}):
            raise ValueError("WarpX CUDA sampling requires a detected NVIDIA compute capability")
        allowed |= CUDA_OPTIONS - {"gpu_compiler", "CMAKE_CUDA_ARCHITECTURES"}
    space = {name: list(choices) for name, choices in values.items() if name in allowed}
    for name, choices in catalog["cpu"].items():
        space[name] = [choices[0] if choice == "default" else choice
                       for choice in space.get(name, choices[:1])]
    space["-O"] = ["-O3" if choice == "default" else choice for choice in space.get("-O", ["-O3"])]
    if architecture(hardware or {}) != "x86":
        for name in ("-march", "-mprefer-vector-width"):
            space.pop(name, None)
    if device == "cuda":
        space.update(WarpX_COMPUTE=["CUDA"], WarpX_IPO=["OFF"], WarpX_SIMD=["OFF"], gpu_compiler=["clang"])
        space["AMReX_GPU_MAX_THREADS"] = [
            "256" if choice == "default" else choice for choice in space.get("AMReX_GPU_MAX_THREADS", ["256"])
        ]
        space["cuda:-O"] = ["-O3" if choice == "default" else choice for choice in space.get("cuda:-O", ["-O3"])]
    else:
        space["WarpX_COMPUTE"] = [choice for choice in values.get("WarpX_COMPUTE", CPU_BACKENDS)
                                  if choice in CPU_BACKENDS] or list(CPU_BACKENDS)
        # The CPU campaign verified these switches leave the compiled application identical.
        space.update(WarpX_SIMD=["OFF"], AMReX_ARRAY4_64BIT_INDEX=["OFF"])
    return space


def commands(config, context, build, device="cpu"):
    catalog = flag_catalog(APPLICATION)
    cmake = {name: value(config, name, choices[0]) for name, choices in catalog["cpu"].items()}
    cmake["WarpX_COMPUTE"] = value(config, "WarpX_COMPUTE", "OMP")
    flags = {name: value(config, name) for name in compiler_flags(APPLICATION) if value(config, name) is not None}
    flags.setdefault("-O", "-O3")
    gpu_flags = []
    if device == "cuda":
        cmake.update(WarpX_COMPUTE="CUDA", WarpX_IPO="OFF", WarpX_SIMD="OFF",
                     CMAKE_CUDA_ARCHITECTURES=config["CMAKE_CUDA_ARCHITECTURES"],
                     AMReX_GPU_MAX_THREADS=value(config, "AMReX_GPU_MAX_THREADS", "256"))
        gpu = {name: value(config, name) for name in CLANG_CUDA_FLAGS if value(config, name) is not None}
        gpu.setdefault("cuda:-O", "-O3")
        gpu_flags = list(gpu.values())

    flags = list(flags.values())
    tail = " ".join(flags)
    configure = ["cmake", "-G", "Ninja", "-S", str(context["source"]), "-B", str(build),
                 f"-DWarpX_amrex_src={context['amrex']}", f"-DWarpX_picsar_src={context['picsar']}",
                 *[f"-D{name}={setting}" for name, setting in (FIXED | cmake).items()],
                 "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                 f"-DCMAKE_C_FLAGS_RELEASE=-DNDEBUG {tail}", f"-DCMAKE_CXX_FLAGS_RELEASE=-DNDEBUG {tail}",
                 "-DCMAKE_CXX_COMPILE_OBJECT=<CMAKE_CXX_COMPILER> <DEFINES> <INCLUDES> <FLAGS> "
                 f"{tail} -o <OBJECT> -c <SOURCE>"]
    if device == "cuda":
        clang, toolkit = context["cuda_toolchain"]
        arch = cmake["CMAKE_CUDA_ARCHITECTURES"]
        if not arch.isdecimal():
            raise ValueError("WarpX Clang CUDA builds require a numeric GPU architecture")
        cuda = [f"--cuda-path={toolkit}", f"--cuda-gpu-arch=sm_{arch}", "--no-offload-new-driver",
                "-Wno-unknown-cuda-version", f"-I{toolkit / 'include' / 'cccl'}"]
        cuda_release = "-DNDEBUG -ffast-math" if cmake.get("WarpX_FASTMATH") == "ON" else "-DNDEBUG"
        targeted = [part for flag in flags for part in ("-Xarch_host", flag)]
        targeted.extend(part for flag in gpu_flags for part in ("-Xarch_device", flag))
        targeted_str = shlex.join(targeted)
        configure.extend([f"-DCMAKE_CUDA_COMPILER={clang}", f"-DCUDAToolkit_ROOT={toolkit}",
                          f"-DCMAKE_CUDA_FLAGS={shlex.join(cuda)}",
                          f"-DCMAKE_CUDA_FLAGS_RELEASE={cuda_release} {targeted_str}",
                          "-DCMAKE_CUDA_COMPILE_OBJECT=<CMAKE_CUDA_COMPILER> <DEFINES> <INCLUDES> <FLAGS> "
                          f"{targeted_str} -x cuda -c <SOURCE> -o <OBJECT>",
                          "-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld",
                          "-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld"])
    else:
        link = ["-fuse-ld=lld"]
        if cmake["WarpX_IPO"] == "ON":
            link.append(f"-Wl,--thinlto-cache-dir={build}/lto,--thinlto-cache-policy=prune_after=0s:cache_size=0%")
            link.extend(f"-Wl,-mllvm,{option}" for flag in flags for option in LTO_LINK.get(flag, []))
        configure.extend([f"-DCMAKE_EXE_LINKER_FLAGS={' '.join(link)}",
                          f"-DCMAKE_SHARED_LINKER_FLAGS={' '.join(link)}"])
    compile_command = ["cmake", "--build", str(build), "--target", "app_3d", "-j", str(context["workers"])]
    bench = [str(build / "bin" / "warpx.3d"), str(INPUT), f"max_step={STEPS}"]
    return configure, compile_command, bench, cmake, flags, gpu_flags


def object_hash(path):
    text = subprocess.run(["llvm-objdump", "-dr", "--no-show-raw-insn", str(path)],
                          capture_output=True, text=True, check=True).stdout
    lines = [l for l in text.splitlines() if "file format" not in l]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() if len(lines) > 3 else ""


def code_hash(build, lto):
    """Hash the disassembly of all objects. Not the linked binary: it embeds build dates and flag
    strings that shift addresses, so it differs even for identical code. Under LTO the objects
    hold bitcode, so use the native objects the linker generated."""
    files = list((build / "lto").glob("llvmcache-*")) if lto else list(build.rglob("*.o"))
    files = [f for f in files if "buildInfo" not in f.name]
    with ThreadPoolExecutor() as pool:
        # A sorted list of hashes: independent of file naming.
        hashes = sorted(h for h in pool.map(object_hash, files) if h)
    if not hashes:
        raise RuntimeError("no code found to hash")
    return hashlib.sha256("".join(hashes).encode()).hexdigest(), len(hashes)


def verify_build(build, source, cmake, flags, record):
    problems = []
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        match = re.match(r"([A-Za-z_0-9]+):([A-Z]+)=(.*)", line)
        if match:
            cache[match[1]] = (match[2], match[3])
    for name, value in cmake.items():
        kind, actual = cache.get(name, ("missing", None))
        # UNINITIALIZED: no option() declares it, so CMake ignored it (BUILD_SHARED_LIBS is a
        # CMake built-in and is checked on the linked binary instead).
        if actual != value or (kind == "UNINITIALIZED" and name != "BUILD_SHARED_LIBS"):
            problems.append(f"{name}={value} but CMake has {actual} ({kind})")
    config = next(build.rglob("AMReX_Config_3D.H"), None)
    defines = set(re.findall(r"^#define (\w+)", config.read_text(), re.M)) if config else set()
    expect = {"AMREX_USE_OMP": cmake["WarpX_COMPUTE"] == "OMP",
              "AMREX_USE_SIMD": cmake["WarpX_SIMD"] == "ON",
              "AMREX_USE_EB": cmake["WarpX_EB"] == "ON",
              "AMREX_USE_FLOAT": cmake["WarpX_PRECISION"] == "SINGLE",
              "AMREX_SINGLE_PRECISION_PARTICLES": cmake["WarpX_PARTICLE_PRECISION"] == "SINGLE",
              "AMREX_USE_FLATTEN_FOR": cmake["AMReX_FLATTEN_FOR"] == "ON",
              "AMREX_ARRAY4_64BIT_INDEX": cmake["AMReX_ARRAY4_64BIT_INDEX"] == "ON"}
    for name, wanted in expect.items():
        if (name in defines) != wanted:
            problems.append(f"{name} defined={name in defines}, expected {wanted}")
    commands = json.loads((build / "compile_commands.json").read_text())
    commands = [c["command"] for c in commands if c["file"].endswith((".cpp", ".cxx"))]
    tail = " ".join(flags)
    for command in commands:
        before_output = command.split(" -o ")[0]
        if not before_output.endswith(tail):
            problems.append("catalog flags are not last in: " + command[-300:])
            break
    # Whole-program settings: check on the WarpX sources, where the effect is wanted.
    warpx = [c for c in commands if str(source / "Source") in c or "unity_0" in c]
    for switch, wanted in {"-flto": cmake["WarpX_IPO"] == "ON",
                           "-ffast-math": cmake["WarpX_FASTMATH"] == "ON",
                           "-fno-math-errno": cmake["AMReX_MATH_ERRNO"] == "OFF"}.items():
        if not warpx or not all((switch in c) == wanted for c in warpx):
            problems.append(f"{switch} on all WarpX sources should be {wanted}")
    if any("unity_0" in c for c in warpx) != (cmake["WarpX_UNITY_BUILD"] == "ON"):
        problems.append("unity build setting did not take effect")
    record["compile_commands_checked"] = len(commands)
    record["sample_compile_command"] = warpx[0] if warpx else None
    if problems:
        raise RuntimeError("flags did not take effect: " + "; ".join(problems))


def verify_cuda_build(build, cmake, host_flags, gpu_flags, record):
    cache = (build / "CMakeCache.txt").read_text()
    for name, value in cmake.items():
        kind = r"[^=]+" if name == "BUILD_SHARED_LIBS" else r"(?!UNINITIALIZED)[^=]+"
        if not re.search(rf"^{re.escape(name)}:{kind}={re.escape(value)}$", cache, re.M):
            raise RuntimeError(f"CUDA CMake option {name}={value} not applied")
    config = next(build.rglob("AMReX_Config_3D.H"), None)
    if not config or not re.search(r"^#define AMREX_USE_CUDA\b", config.read_text(), re.M):
        raise RuntimeError("AMReX CUDA backend was not enabled")
    if not re.search(rf"^#define AMREX_GPU_MAX_THREADS {re.escape(cmake['AMReX_GPU_MAX_THREADS'])}$",
                     config.read_text(), re.M):
        raise RuntimeError("AMReX GPU block size was not applied")
    commands = json.loads((build / "compile_commands.json").read_text())
    commands = [c["command"] for c in commands if "clang++" in c["command"] and "-x cuda" in c["command"]]
    if not commands or any(flag not in command for command in commands for flag in host_flags + gpu_flags):
        raise RuntimeError("CUDA compiler flags missing from compile commands")
    record["compile_commands_checked"] = len(commands)
    record["sample_compile_command"] = commands[0]


def parse_run(text):
    step = re.findall(r"^STEP (\d+) ends", text, re.M)
    evolve = re.search(r"^Total Time\s*:\s*([\d.eE+-]+)", text, re.M)
    region = re.search(r"^WarpX::Evolve\(\)\s+\d+\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
                       text.split("Incl. Min")[-1], re.M)
    if not step or not evolve or not region:
        raise RuntimeError("could not parse WarpX output")
    return int(step[-1]), float(evolve[1]), float(region[2])


def benchmark(config, context, build, output, system, device="cpu", *, timings=None):
    timings = timings if timings is not None else {}
    timings.update(configure_seconds=None, compile_seconds=None, benchmark_execution_seconds=None)

    def timed_run(key, command, **kwargs):
        started = time.perf_counter()
        try:
            return subprocess.run(command, **kwargs)
        finally:
            timings[key] = (timings[key] or 0.0) + time.perf_counter() - started

    record = {"run_id": f"{output.parent.name}-{output.name}", "device": device,
              "source": str(context["source"]), "status": "running", "config": config}
    write_json(output / "system.json", system)
    (output / "source.yml").write_text("project_name: warpx\n")
    try:
        configure, compile_command, bench, cmake, flags, gpu_flags = commands(config, context, build, device)
        sources = {"warpx": context["source"], "amrex": context["amrex"], "picsar": context["picsar"]}
        vir_simd = Path(os.environ.get("VIR_SIMD_SRC", "/opt/src/vir-simd")).expanduser()
        if vir_simd.is_dir():
            sources["vir-simd"] = vir_simd
        record["source_git"] = {name: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"],
                                                              text=True).strip()
                                for name, path in sources.items()}
        threads = context["threads"] if cmake["WarpX_COMPUTE"] == "OMP" else 1
        record.update(cmake=cmake, compiler_flags=flags, cuda_compiler_flags=gpu_flags, threads=threads,
                      configure_command=configure, build_command=compile_command, benchmark_command=bench)
        write_json(output / "build.json", record)
        # WarpX force-caches options which can leak into another configuration.
        if build.exists():
            shutil.rmtree(build)
        with (output / "build.log").open("w") as log:
            for key, command in (("configure_seconds", configure), ("compile_seconds", compile_command)):
                print("+", shlex.join(command), flush=True)
                timed_run(key, command, stdout=log, stderr=subprocess.STDOUT, check=True)
        record["build_time_seconds"] = timings["configure_seconds"] + timings["compile_seconds"]
        if device == "cuda":
            verify_cuda_build(build, cmake, flags, gpu_flags, record)
        else:
            verify_build(build, context["source"], cmake, flags, record)
        binary = Path(bench[0]).resolve(strict=True)
        linked = subprocess.check_output(["ldd", str(binary)], text=True)
        libraries = sorted({path for path in map(Path, re.findall(r"=> (\S+)", linked))
                            if path.is_relative_to(build.resolve())})
        if bool(libraries) != (cmake["BUILD_SHARED_LIBS"] == "ON"):
            raise RuntimeError("flags did not take effect: BUILD_SHARED_LIBS")
        if device == "cpu" and ("libomp" in linked) != (cmake["WarpX_COMPUTE"] == "OMP"):
            raise RuntimeError("flags did not take effect: WarpX_COMPUTE")
        code, objects = code_hash(build, cmake["WarpX_IPO"] == "ON")
        record["binary"] = {"name": binary.name, "linked_build_libraries": [path.name for path in libraries],
                            "size_bytes": sum(path.stat().st_size for path in [binary, *libraries]),
                            "code_sha256": code, "hashed_objects": objects}
        if device == "cuda":
            record["binary"]["code_hash_scope"] = "host object disassembly; excludes CUDA device code"
        work = build / "run"
        work.mkdir()
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_PLACES": "cores", "OMP_PROC_BIND": "close"}
        samples, totals = [], []
        with (output / "benchmark.log").open("w") as log:
            for _ in range(REPETITIONS):
                done = timed_run("benchmark_execution_seconds", bench, cwd=work, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                log.write(done.stdout)
                done.check_returncode()
                steps, total, evolve = parse_run(done.stdout)
                if steps != STEPS or not all(math.isfinite(t) and t > 0 for t in (total, evolve)):
                    raise ValueError(f"unexpected WarpX step count or timing: steps={steps}, total={total}, evolve={evolve}")
                samples.append(evolve)
                totals.append(total)
        mean = statistics.mean(samples)
        result = [{"backends": device.upper(), "n_threads": threads, "steps": STEPS, "particles": PARTICLES,
                   "samples_evolve_seconds": samples, "samples_total_seconds": totals,
                   "avg_evolve_seconds": mean,
                   "stddev_evolve_seconds": statistics.stdev(samples) if len(samples) > 1 else 0.0,
                   "avg_particle_steps_per_second": PARTICLES * STEPS / mean}]
        score = performance(result)
        if not math.isfinite(score) or score <= 0:
            raise ValueError("benchmark performance must be positive and finite")
        record.update(status="completed", performance=score,
                      benchmark_wall_seconds=timings["benchmark_execution_seconds"], **timings)
        write_json(output / "build.json", record)
        write_json(output / "benchmark.json", result)
        return score
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError) as error:
        record.pop("performance", None)
        record.update(status="failed", error=str(error), **timings)
        write_json(output / "build.json", record)
        raise RuntimeError(f"build/benchmark failed; see {output}: {error}") from error
