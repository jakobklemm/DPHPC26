"""Live active sampling of llama.cpp on this machine (ml.main active-sampling).

The session itself is in live.py; this module builds and benchmarks one
configuration like llama_gpu_bench-profile.py.

Work folder layout (container setup creates it; DATA_DIR, default /data):
  llama.cpp/   pinned source checkout
  gguf/        inference weights (GGUF_NAME)
  build/       build directories, one per session
"""

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from .load import DEFAULT
from .load_llama import APPLICATION, UNIT, performance  # UNIT: read by ml/live.py as app.UNIT
from .live import write_json
from .live_clang import MANAGED_COMPILER_OPTIONS, cuda_configure_args, cuda_toolchain
from .validation import CLANG_CUDA_FLAGS, compiler_flags


GGUF_NAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
RESULTS = "llama"   # folder name: sessions go to <workdir>/active-sampling/llama
WORKLOAD = json.dumps([[0, 128], [512, 0]])  # pp512/tg128, as the loader writes it


def prepare(work, device, *, source=None, threads=None):
    if source is None and device == "cuda":
        source = os.environ.get("LLAMA_CLANG_SRC")
    if threads is None and (env_threads := os.environ.get("LLAMA_THREADS")):
        threads = int(env_threads)
    if threads is not None and threads <= 0:
        raise ValueError("threads must be positive")
    source = Path(source or work / "llama.cpp").expanduser().resolve()
    model = work / "gguf" / GGUF_NAME
    if not (source / "CMakeLists.txt").is_file() or not model.is_file():
        raise ValueError(f"llama.cpp source at {source} or model at {model} missing; "
                         "run container setup or pass --workdir and --source")
    context = {"source": source, "model": model}
    if threads is not None:
        context["threads"] = threads
    if device == "cuda":
        cmake = source / "ggml" / "src" / "ggml-cuda" / "CMakeLists.txt"
        if not cmake.is_file() or 'CMAKE_CUDA_COMPILER_ID STREQUAL "Clang"' not in cmake.read_text():
            raise ValueError("live CUDA sampling requires a llama.cpp tree with llama/clang-cuda.patch; "
                             "pass the prepared checkout with --source")
        context["cuda_toolchain"] = cuda_toolchain()
    return context


def workload(context):
    return WORKLOAD


def sampling_space(values, device, hardware=None):
    """Keep learned tuning choices, but fix the backend for this session."""
    values = {name: list(choices) for name, choices in values.items()
              if name not in MANAGED_COMPILER_OPTIONS}
    if device == "cpu":
        values = {name: choices for name, choices in values.items()
                  if not name.startswith(("CMAKE_CUDA_", "GGML_CUDA_", "CMAKE_VULKAN_",
                                          "GGML_VULKAN_", "GGML_VK_", "cuda:"))}
    else:
        values["gpu_compiler"] = ["clang"]
    values.update(CMAKE_C_COMPILER=["clang"], CMAKE_CXX_COMPILER=["clang++"])
    values.update(GGML_CPU=["ON"], GGML_CUDA=["ON" if device == "cuda" else "OFF"],
                  GGML_VULKAN=["OFF"], GGML_HIP=["OFF"], GGML_SYCL=["OFF"], GGML_METAL=["OFF"])
    return values


def build_jobs():
    """Parallel compile jobs (-j): all logical CPUs this process may use, like nproc
    and the default of llama_gpu_bench-profile.py --workers."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS
        return os.cpu_count() or 1


def commands(config, context, build, device="cuda"):
    compiler = compiler_flags(APPLICATION)
    cmake = {name: str(value) for name, value in config.items()
             if name not in compiler and name not in MANAGED_COMPILER_OPTIONS
             and name not in CLANG_CUDA_FLAGS and value != DEFAULT}
    flags = [str(value) for name, value in config.items()
             if name in compiler and value != DEFAULT]
    cuda_flags = []
    # Match llama_gpu_bench-profile.py, called by the training-data subset runner.
    optimization = [] if any(flag.startswith("-O") for flag in flags) else ["-O3"]
    release_flags = " ".join(["-g", "-DNDEBUG", *optimization, *flags])
    configure = ["cmake", "-S", str(context["source"]), "-B", str(build),
                 "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=clang",
                 "-DCMAKE_CXX_COMPILER=clang++", f"-DCMAKE_C_FLAGS_RELEASE={release_flags}",
                 f"-DCMAKE_CXX_FLAGS_RELEASE={release_flags}",
                 "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                 "-DLLAMA_BUILD_SERVER=OFF"]
    configure.extend(f"-D{name}={value}" for name, value in cmake.items())
    if device == "cuda":
        cuda_flags = [str(value) for name, value in config.items()
                      if name in CLANG_CUDA_FLAGS and value != DEFAULT]
        if not (arch := cmake.get("CMAKE_CUDA_ARCHITECTURES")):
            raise ValueError("cannot determine the CUDA architecture of the target GPU")
        arch = arch.split(";")[0].split("-")[0]
        # ggml uses the architecture-specific targets for Blackwell.
        if re.fullmatch(r"12[0-9]", arch):
            arch += "a"
        toolchain = context["cuda_toolchain"]
        configure.extend(cuda_configure_args(toolchain, arch, cuda_flags,
                                             extra_flags=[f"-I{toolchain[1] / 'include' / 'cccl'}"]))
    compile_command = ["cmake", "--build", str(build), "--target", "llama-bench", "-j", str(build_jobs())]
    benchmark = [str(build / "bin" / "llama-bench"), "-m", str(context["model"]),
                 "-ngl", "99" if device == "cuda" else "0",
                 "-p", "512", "-n", "128", "-r", "3", "-o", "json"]
    if context.get("threads") is not None:
        benchmark.extend(["-t", str(context["threads"])])
    return configure, compile_command, benchmark, cmake, flags, cuda_flags


def benchmark(config, context, build, output, system, device="cuda", *, timings=None):
    timings = timings if timings is not None else {}
    timings.update(configure_seconds=None, compile_seconds=None, benchmark_execution_seconds=None)

    def timed_run(key, command, **kwargs):
        start = time.perf_counter()
        try:
            return subprocess.run(command, **kwargs)
        finally:
            timings[key] = time.perf_counter() - start

    record = {"run_id": f"{output.parent.name}-{output.name}", "config": config,
              "device": device, "source": str(context["source"]), "model": str(context["model"]),
              "status": "running"}
    write_json(output / "system.json", system)
    (output / "source.yml").write_text("project_name: llama.cpp\n")
    try:
        configure, compile_command, bench, cmake, flags, cuda_flags = commands(config, context, build, device)
        record.update(cmake_definitions_in_order=[f"-D{k}={v}" for k, v in cmake.items()],
                      compiler_flags=flags, configure_command=configure, build_command=compile_command,
                      build_jobs=int(compile_command[-1]), benchmark_command=bench)
        if device == "cuda":
            record.update(cuda_compiler="clang", cuda_flags=cuda_flags)
        write_json(output / "build.json", record)
        # Like llama_gpu_bench-profile.py: forget the previous build's CMake settings (cmake --fresh),
        # so an option this build does not pass gets its default, not the previous build's value.
        # Object files are kept, so unchanged sources are not recompiled.
        (build / "CMakeCache.txt").unlink(missing_ok=True)
        shutil.rmtree(build / "CMakeFiles", ignore_errors=True)
        build_start = time.perf_counter()
        with (output / "build.log").open("w") as log:
            for key, command in (("configure_seconds", configure), ("compile_seconds", compile_command)):
                print("+", shlex.join(command), flush=True)
                timed_run(key, command, stdout=log, stderr=subprocess.STDOUT, check=True)
        record["build_time_seconds"] = time.perf_counter() - build_start
        # Only publish benchmark.json after validation; the loader must not ingest failed runs.
        raw = output / "benchmark.raw.json"
        with raw.open("w") as stdout, (output / "benchmark.log").open("w") as stderr:
            benchmark_start = time.perf_counter()
            timed_run("benchmark_execution_seconds", bench, stdout=stdout, stderr=stderr, check=True)
        results = json.loads(raw.read_text())
        expected = {(512, 0), (0, 128)}
        if (not isinstance(results, list) or len(results) != 2
                or {(row["n_prompt"], row["n_gen"]) for row in results} != expected
                or any(not math.isfinite(row["avg_ns"]) or row["avg_ns"] <= 0 for row in results)
                or any(device not in row.get("backends", "").lower() for row in results)
                or (device == "cpu" and any(row.get("n_gpu_layers") != 0 for row in results))):
            raise ValueError("benchmark returned an unexpected workload, backend, or timing")
        score = performance(results)
        if not math.isfinite(score) or score <= 0:
            raise ValueError("benchmark performance must be positive and finite")
        record["benchmark_wall_seconds"] = time.perf_counter() - benchmark_start
        raw.replace(output / "benchmark.json")
        record.update(status="completed", performance=score)
        return score
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        record.update(status="failed", error=str(error))
        raise RuntimeError(f"build/benchmark failed; see {output}: {error}") from error
    finally:
        record.update(timings)
        write_json(output / "build.json", record)
