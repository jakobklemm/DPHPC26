"""Live MILC active sampling with the CPU and QUDA campaign workloads."""

import hashlib
import json
import math
import os
import platform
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
from .load_milc import APPLICATION, UNIT, cuda_flag_groups, cuda_options, performance, quda_arch, workload_label
from .validation import architecture, compiler_flags, flag_catalog, value


# macOS (Apple clang, CPU-only ARM runs): Apple's linker and binutils instead of lld/llvm-ar/ldd.
DARWIN = platform.system() == "Darwin"
OBJDUMP = "objdump" if DARWIN else "llvm-objdump"   # Apple's objdump is llvm-objdump
# The application is hardcoded: ks_imp_rhmc / su3_rhmd_hisq.
SUBDIR, TARGET = "ks_imp_rhmc", "su3_rhmd_hisq"


# The LTO link runs the optimizer again and ignores these clang switches, so repeat them for lld.
LTO_LINK = {"-fno-vectorize": ["-vectorize-loops=false"],
            "-fno-slp-vectorize": ["-vectorize-slp=false"],
            "-fno-unroll-loops": ["-unroll-runtime=false", "-unroll-allow-partial=false",
                                  "-unroll-full-max-count=0"]}


# What su3_rhmd_hisq needs from QUDA (staggered operators + MILC interface); the same in every build.
QUDA_FIXED = {"CMAKE_BUILD_TYPE": "RELEASE", "QUDA_TARGET_TYPE": "CUDA", "QUDA_DIRAC_DEFAULT_OFF": "ON",
              "QUDA_DIRAC_STAGGERED": "ON", "QUDA_INTERFACE_MILC": "ON", "QUDA_INTERFACE_QDP": "OFF",
              "QUDA_BUILD_ALL_TESTS": "OFF", "QUDA_MPI": "OFF", "QUDA_QMP": "OFF",
              "QUDA_BUILD_SHAREDLIB": "ON", "QUDA_DOWNLOAD_CCCL": "ON", "QUDA_DOWNLOAD_EIGEN": "ON",
              "CMAKE_C_COMPILER": "clang", "CMAKE_CXX_COMPILER": "clang++", "CMAKE_CUDA_COMPILER": "clang++",
              "CMAKE_C_FLAGS_RELEASE": "-O3", "CMAKE_CXX_FLAGS_RELEASE": "-O3"}


RESULTS = "milc"
STEPS = 10
LATTICE = {"cpu": 8, "cuda": 16}
REPETITIONS = {"cpu": 5, "cuda": 3}
INPUT = REPOSITORY_ROOT / "milc" / "inputs_bench.template"
PARAMETERS = Path(SUBDIR) / "test" / "rationals.sample.su3_rhmc_hisq"


def workload_for_device(device):
    return workload_label(device, f"{LATTICE[device]}^4", STEPS)


def prepare(work, device, *, source=None, workers=None, threads=None):
    folder = work / "milc"
    source = Path(source or os.environ.get("MILC_SRC") or folder / "milc-src").expanduser().resolve()
    if not (source / "CMakeLists.txt").is_file():
        raise ValueError(f"MILC source tree missing: {source}")
    if not (source / PARAMETERS).is_file():
        raise ValueError(f"MILC benchmark parameters missing: {source / PARAMETERS}")
    data = Path(os.environ.get("MILC_DATA") or folder).expanduser().resolve()
    lattice = LATTICE[device]
    lattice_file = data / ("lattice.l" + str(lattice) * 4)
    if not lattice_file.is_file():
        raise ValueError(f"MILC benchmark lattice missing: {lattice_file}; run milc/make_lattice.py --size {lattice}")
    llvm_bin = os.environ.get("LLVM_BIN")
    if not llvm_bin:
        objdump = shutil.which("llvm-objdump")
        llvm_bin = str(Path(objdump).parent) if objdump else "/usr/bin"
    context = {"source": source, "lattice": lattice_file, "llvm_bin": llvm_bin,
               "workers": workers or 4, "threads": threads or 8, "device": device}
    if device == "cuda":
        quda = Path(os.environ.get("QUDA_SRC") or folder / "quda-src").expanduser().resolve()
        if not (quda / "CMakeLists.txt").is_file():
            raise ValueError(f"QUDA source tree missing: {quda}")
        context.update(quda_source=quda, cuda_toolchain=cuda_toolchain(),
                       quda_cuda_extra=os.environ.get("QUDA_CUDA_EXTRA", "").strip(),
                       quda_reuse=os.environ.get("QUDA_REUSE") == "1")
    return context


def workload(context):
    return workload_for_device(context["device"])


def sampling_space(values, device, hardware=None):
    catalog = flag_catalog(APPLICATION)
    allowed = catalog["cpu"].keys() | compiler_flags(APPLICATION).keys()
    if device == "cuda":
        if not quda_arch(hardware or {}):
            raise ValueError("MILC CUDA sampling requires a detected NVIDIA compute capability")
        allowed |= cuda_options().keys()
    space = {name: list(choices) for name, choices in values.items()
             if name in allowed and name != "QUDA_GPU_ARCH"}
    for name, choices in catalog["cpu"].items():
        space[name] = [choices[0] if choice == "default" else choice
                       for choice in space.get(name, choices[:1])]
    space["-O"] = ["-O3" if choice == "default" else choice for choice in space.get("-O", ["-O3"])]
    space["-flto"] = ["-fno-lto" if choice == "default" else choice
                     for choice in space.get("-flto", ["-fno-lto"])]
    if architecture(hardware or {}) == "arm":
        for name in ("-march", "-mprefer-vector-width", "INLINE_SSE", "INLINE_SSE_GLOBAL"):
            space.pop(name, None)
        space.update(INLINE_SSE=["OFF"], INLINE_SSE_GLOBAL=["OFF"])
    elif architecture(hardware or {}) == "x86":
        space.pop("-mcpu", None)
    space["WANTQUDA"] = ["ON" if device == "cuda" else "OFF"]
    if device == "cuda":
        device_options = catalog["device"]["CUDA"]
        for name, choices in device_options.items():
            if not name.startswith("QUDA_"):
                space[name] = [choices[0] if choice == "default" else choice
                               for choice in space.get(name, choices[:1])]
        space.update(GPU_FN_CG=["ON"], gpu_compiler=["clang"])
        space["cuda:-O"] = ["-O3" if choice == "default" else choice for choice in space.get("cuda:-O", ["-O3"])]
    return space


def commands(config, context, build, device="cpu", *, quda_dir=None):
    catalog = flag_catalog(APPLICATION)
    cmake = {name: value(config, name, choices[0]) for name, choices in catalog["cpu"].items()}
    cmake["WANTQUDA"] = "OFF"
    flags = {name: value(config, name) for name in compiler_flags(APPLICATION) if value(config, name) is not None}
    flags.setdefault("-O", "-O3")
    flags.setdefault("-flto", "-fno-lto")
    if device == "cuda":
        cmake.update({name: value(config, name, choices[0]) for name, choices in catalog["device"]["CUDA"].items()
                      if not name.startswith("QUDA_")})
    flags = list(flags.values())
    tail = " ".join(flags)
    lto = any(flag.startswith("-flto") for flag in flags)
    link = [] if DARWIN else ["-fuse-ld=lld"]
    if lto:
        link.append(f"-Wl,-object_path_lto,{build}/lto/obj" if DARWIN else f"-Wl,--lto-obj-path={build}/lto/obj")
        link.extend(f"-Wl,-mllvm,{option}" for flag in flags for option in LTO_LINK.get(flag, []))
    configure = ["cmake", "-G", "Ninja", "-S", str(context["source"]), "-B", str(build),
                 *[f"-D{name}={setting}" for name, setting in (cmake_defaults(context["llvm_bin"]) | cmake).items()],
                 f"-DCMAKE_C_FLAGS_RELEASE=-DNDEBUG {tail}", f"-DCMAKE_CXX_FLAGS_RELEASE=-DNDEBUG {tail}",
                 # Repeat the flags at the end so a project option cannot override a sampled flag.
                 *[f"-DCMAKE_{lang}_COMPILE_OBJECT=<CMAKE_{lang}_COMPILER> <DEFINES> <INCLUDES> <FLAGS> "
                   f"{tail} -o <OBJECT> -c <SOURCE>" for lang in ("C", "CXX")],
                 f"-DCMAKE_EXE_LINKER_FLAGS={' '.join(link)}"]
    if device == "cuda":
        configure.extend([f"-DQUDA_DIR={quda_dir}", f"-DCUDAToolkit_ROOT={context['cuda_toolchain'][1]}"])
    compile_command = ["cmake", "--build", str(build), "--target", TARGET, "-j", str(context["workers"])]
    bench = [str(build / SUBDIR / TARGET), "bench.in"]
    return configure, compile_command, bench, cmake, flags, lto


def cmake_defaults(llvm_bin):
    return {"SUBDIR": SUBDIR, "MPP": "OFF", "CMAKE_BUILD_TYPE": "Release", "CMAKE_C_COMPILER": "clang",
            "CMAKE_CXX_COMPILER": "clang++",
            "CMAKE_AR": "/usr/bin/ar" if DARWIN else f"{llvm_bin}/llvm-ar",
            "CMAKE_RANLIB": "/usr/bin/ranlib" if DARWIN else f"{llvm_bin}/llvm-ranlib"}


def object_hash(path):
    text = subprocess.run([OBJDUMP, "-dr", "--no-show-raw-insn", str(path)],
                          capture_output=True, text=True, check=True).stdout
    lines = [l for l in text.splitlines() if "file format" not in l]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest() if len(lines) > 3 else ""


def code_hash(build, lto):
    """Hash the disassembly of all objects: the linked binary embeds strings that shift addresses.
    Under LTO the objects hold bitcode, so use the native code the linker generated. show_generic*
    only prints the option names."""
    if lto and DARWIN:  # ld64 -object_path_lto: one file (full LTO) or a directory of objects (thin)
        files = [f for f in (build / "lto").rglob("*") if f.is_file()]
    else:
        files = list((build / "lto").glob("obj*")) if lto else list(build.rglob("*.o"))
    files = [f for f in files if "show_generic" not in f.name]
    with ThreadPoolExecutor() as pool:
        hashes = sorted(h for h in pool.map(object_hash, files) if h)
    if not hashes:
        raise RuntimeError("no code found to hash")
    return hashlib.sha256("".join(hashes).encode()).hexdigest(), len(hashes)


def verify_build(build, cmake, flags, record):
    problems = []
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        match = re.match(r"([A-Za-z_0-9]+):([A-Z]+)=(.*)", line)
        if match:
            cache[match[1]] = (match[2], match[3])
    for name, value in ({"SUBDIR": SUBDIR, "MPP": "OFF"} | cmake).items():
        kind, actual = cache.get(name, ("missing", None))
        if actual != value or kind == "UNINITIALIZED":
            problems.append(f"{name}={value} but CMake has {actual} ({kind})")
    text = subprocess.check_output(["ninja", "-C", str(build), "-t", "commands", TARGET], text=True)
    commands = [l for l in text.splitlines() if " -c " in l]
    sources = [c for c in commands if f"/{TARGET}.dir/" in c]
    libs = [c for c in commands if "/libraries/" in c.split(" -c ")[-1] and "crc32" not in c]
    tail = " ".join(flags)
    for command in commands:
        if not command.split(" -o ")[0].endswith(tail):
            problems.append("catalog flags are not last in: " + command[-300:])
            break
    words = [set(c.split()) for c in sources]
    expect = {f"-DMILC_PRECISION={p}": cmake["PRECISION"] == p for p in ("1", "2")}
    expect |= {"-DOMP": cmake["OMP"] == "ON", "-DC_INLINE": cmake["INLINE_C"] == "ON",
               "-DC_GLOBAL_INLINE": cmake["INLINE_C_GLOBAL"] == "ON",
               "-DSSE_INLINE": cmake["INLINE_SSE"] == "ON",
               "-DSSE_GLOBAL_INLINE": cmake["INLINE_SSE_GLOBAL"] == "ON",
               "-DHAVE_QUDA": cmake["WANTQUDA"] == "ON", "-DKS_MULTICG=" + cmake["KS_MULTICG"]: True}
    for define, wanted in expect.items():
        if not words or not all((define in w) == wanted for w in words):
            problems.append(f"{define} on all sources should be {wanted}")
    if any(sum(x.startswith("-DKS_MULTICG=") for x in w) != 1 for w in words):
        problems.append("KS_MULTICG is defined more than once")
    if not libs or not all(f"-DMILC_PRECISION={cmake['PRECISION']}" in c for c in libs):
        problems.append("libraries have the wrong precision")
    # The last switch of each kind wins; nothing but the catalog may set one after it.
    record["compile_commands_checked"] = len(commands)
    record["sample_compile_command"] = sources[0] if sources else None
    if problems:
        raise RuntimeError("flags did not take effect: " + "; ".join(problems))


def parse_run(text):
    seconds = re.search(r"^Aggregate time to do one trajectory\s+([\d.eE+-]+)", text, re.M)
    total = re.search(r"^Time = ([\d.eE+-]+) seconds", text, re.M)
    iters = re.search(r"^total_iters = (\d+)", text, re.M)
    plaq = re.findall(r"^PLAQ:\s+(\S+)\s+(\S+)", text, re.M)
    if not (seconds and total and iters and plaq and "RUNNING COMPLETED" in text):
        raise RuntimeError("could not parse MILC output")
    if "NOT converged" in text:
        raise RuntimeError("the CG solver did not converge")
    return float(seconds[1]), float(total[1]), int(iters[1]), [float(x) for x in plaq[-1]]


def git_head(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def cache_values(build):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        match = re.match(r"([A-Za-z_0-9]+):([A-Z]+)=(.*)", line)
        if match:
            cache[match[1]] = match[3]
    return cache


def verify_quda(build, quda, cuda_flags, arch, info):
    tail = " ".join(cuda_flags)
    # The options must be in the cache, and every CUDA compile must carry our GPU flags.
    cache = cache_values(build)
    problems = [f"{n}={v} but CMake has {cache.get(n)}" for n, v in quda.items() if cache.get(n) != v]
    text = subprocess.check_output(["ninja", "-C", str(build), "-t", "commands", "quda"], text=True)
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


def gpu_code(install, llvm_bin):
    """Size and md5 of libquda.so's GPU code (.nv_fatbin): equal md5 = identical GPU kernels."""
    try:   # informational only: never fails the configuration
        lib = next(install.rglob("libquda.so"))
        dump = install.parent / "nv_fatbin.bin"
        subprocess.run([f"{llvm_bin}/llvm-objcopy", "--dump-section", f".nv_fatbin={dump}", str(lib), "/dev/null"],
                       check=True, capture_output=True)
        data = dump.read_bytes()
        dump.unlink()
        return {"nv_fatbin_bytes": len(data), "nv_fatbin_md5": hashlib.md5(data).hexdigest()}
    except (OSError, StopIteration, subprocess.CalledProcessError) as error:
        return {"error": str(error)[:300]}


def needed_libraries(binary, llvm_bin):
    text = subprocess.check_output([f"{llvm_bin}/llvm-readelf", "-d", str(binary)], text=True)
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", text)


def build_quda(config, context, build, output, record, run_build, log):
    catalog = flag_catalog(APPLICATION)
    arch = config["QUDA_GPU_ARCH"]
    quda = {name: value(config, name) for name in catalog["quda"] if value(config, name) is not None}
    quda["QUDA_GPU_ARCH"] = arch
    cuda_flags = {name: value(config, name) for name in cuda_flag_groups() if value(config, name) is not None}
    cuda_flags.setdefault("cuda:-O", "-O3")
    cuda_flags = list(cuda_flags.values())
    clang, toolkit = context["cuda_toolchain"]
    tools = {"clang": subprocess.check_output([clang, "--version"], text=True).splitlines()[0],
             "cmake": subprocess.check_output(["cmake", "--version"], text=True).splitlines()[0],
             "cuda": subprocess.check_output([toolkit / "bin" / "nvcc", "--version"], text=True).splitlines()[-1],
             "cuda_home": str(toolkit), "clang_path": str(clang)}
    extra = context["quda_cuda_extra"]
    cpm_cache = os.environ.get("CPM_SOURCE_CACHE")
    fixed = {**QUDA_FIXED, "CMAKE_CUDA_COMPILER": clang}
    identity = {"options": quda, "cuda_flags": cuda_flags, "commit": record["source_git"]["quda"],
                "fixed": fixed, "toolchain": tools, "cuda_extra": extra, "cpm_source_cache": cpm_cache}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    cache_root = Path(os.environ.get("QUDA_CACHE") or build.parent).expanduser().resolve()
    target = cache_root / f"{output.parent.name}-quda-cache" / key
    install = target / "install"
    marker = target / "quda-build.json"
    info = {"key": key, "options": quda, "cuda_flags": cuda_flags, "install": str(install), "reused": False}
    record.update(quda=info, gpu_arch=arch, cuda_compiler="clang", cuda_flags=cuda_flags,
                  quda_options=quda, toolchain=tools)
    if context["quda_reuse"] and marker.is_file():
        if cmake_config := next(install.rglob("QUDAConfig.cmake"), None):
            built = json.loads(marker.read_text())
            info.update(reused=True, built_in_run=built["run_id"],
                        build_time_seconds=built["build_time_seconds"],
                        compile_commands_checked=built["compile_commands_checked"])
            log.write(f"# reusing QUDA build {key} from run {built['run_id']}\n")
            return cmake_config.parent

    if target.exists():
        shutil.rmtree(target)
    qbuild = build / "quda"
    cuda = [f"--cuda-gpu-arch={arch}", f"--cuda-path={toolkit}",
            "--no-offload-new-driver", "-Wno-unknown-cuda-version"]
    configure = ["cmake", "-G", "Ninja", "-S", str(context["quda_source"]), "-B", str(qbuild),
                 *[f"-D{name}={setting}" for name, setting in (fixed | quda).items()],
                 f"-DCUDAToolkit_ROOT={toolkit}",
                 f"-DCMAKE_CUDA_FLAGS={shlex.join(cuda)}{f' {extra}' if extra else ''}",
                 f"-DCMAKE_CUDA_FLAGS_RELEASE={shlex.join(cuda_flags)}", f"-DCMAKE_INSTALL_PREFIX={install}"]
    if cpm_cache:
        configure.append(f"-DCPM_SOURCE_CACHE={cpm_cache}")
    compile_command = ["cmake", "--build", str(qbuild), "-j", str(context["workers"])]
    install_command = ["cmake", "--install", str(qbuild)]
    info.update(configure_command=configure, build_command=compile_command, install_command=install_command)
    if extra:
        info["cuda_extra"] = extra
    write_json(output / "build.json", record)
    start = time.perf_counter()
    run_build("configure_seconds", configure, log)
    run_build("compile_seconds", compile_command, log)
    verify_quda(qbuild, quda, cuda_flags, arch, info)
    run_build("compile_seconds", install_command, log)
    cmake_config = next(install.rglob("QUDAConfig.cmake"), None)
    if cmake_config is None:
        raise RuntimeError(f"QUDA did not install QUDAConfig.cmake in {install}")
    shutil.rmtree(qbuild)
    info.update(build_time_seconds=time.perf_counter() - start, gpu_code=gpu_code(install, context["llvm_bin"]))
    write_json(marker, {**identity, "run_id": record["run_id"], "build_time_seconds": info["build_time_seconds"],
                        "compile_commands_checked": info["compile_commands_checked"]})
    return cmake_config.parent


def benchmark(config, context, build, output, system, device="cpu", *, timings=None):
    timings = timings if timings is not None else {}
    timings.update(configure_seconds=None, compile_seconds=None, benchmark_execution_seconds=None)

    def timed_run(key, command, **kwargs):
        start = time.perf_counter()
        try:
            return subprocess.run(command, **kwargs)
        finally:
            timings[key] = (timings[key] or 0.0) + time.perf_counter() - start

    def run_build(key, command, log):
        print("+", shlex.join(command), flush=True)
        log.write(f"+ {shlex.join(command)}\n")
        log.flush()
        timed_run(key, command, stdout=log, stderr=subprocess.STDOUT, check=True)

    record = {"run_id": f"{output.parent.name}-{output.name}", "device": device, "source": str(context["source"]),
              "lattice_file": str(context["lattice"]), "status": "running", "config": config}
    write_json(output / "system.json", system)
    (output / "source.yml").write_text("project_name: milc\n")
    try:
        record["source_git"] = {"milc": git_head(context["source"])}
        if device == "cuda":
            record["source_git"]["quda"] = git_head(context["quda_source"])
        if build.exists():
            shutil.rmtree(build)
        with (output / "build.log").open("w") as log:
            quda_dir = build_quda(config, context, build, output, record, run_build, log) if device == "cuda" else None
            milc_build = build / "milc" if device == "cuda" else build
            configure, compile_command, bench, cmake, flags, lto = commands(
                config, context, milc_build, device, quda_dir=quda_dir)
            threads = context["threads"] if cmake["OMP"] == "ON" else 1
            record.update(cmake=cmake, compiler_flags=flags, configure_command=configure, build_command=compile_command,
                          benchmark_command=bench, threads=threads)
            write_json(output / "build.json", record)
            (milc_build / "lto").mkdir(parents=True)
            run_build("configure_seconds", configure, log)
            run_build("compile_seconds", compile_command, log)
        record["build_time_seconds"] = timings["configure_seconds"] + timings["compile_seconds"]
        verify_build(milc_build, cmake, flags, record)
        binary = Path(bench[0]).resolve(strict=True)
        linked = subprocess.check_output([*(["otool", "-L"] if DARWIN else ["ldd"]), str(binary)], text=True)
        binary_record = {"name": binary.name, "size_bytes": binary.stat().st_size}
        use_omp = cmake["OMP"] == "ON"
        if device == "cuda":
            needed = needed_libraries(binary, context["llvm_bin"])
            use_omp = use_omp or record["quda_options"].get("QUDA_OPENMP") == "ON"
            if "libquda.so" not in needed or record["quda"]["install"] not in linked:
                raise RuntimeError("binary does not use this build's libquda.so")
            binary_record["needed"] = needed
            openmp_linked = any("libomp" in name for name in needed)
        else:
            openmp_linked = "libomp" in linked
        if openmp_linked != use_omp:
            raise RuntimeError("flags did not take effect: OMP")
        code, objects = code_hash(milc_build, lto)
        record["binary"] = {**binary_record, "code_sha256": code, "hashed_objects": objects}

        work = build / "run"
        work.mkdir()
        (work / "rationals").symlink_to(context["source"] / PARAMETERS)
        (work / "lattice").symlink_to(context["lattice"])
        lattice = LATTICE[device]
        inputs = INPUT.read_text().replace(f"/opt/src/milc/{PARAMETERS.as_posix()}", "rationals")
        inputs = re.sub(r"^(n[xyzt]) 8$", rf"\g<1> {lattice}", inputs, flags=re.M)
        for key, setting in {"@WARMS@": "0", "@STEPS@": str(STEPS), "@SAVE@": "forget",
                             "@LOAD@": "reload_serial lattice"}.items():
            inputs = inputs.replace(key, setting)
        (work / "bench.in").write_text(inputs)
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_PLACES": "cores", "OMP_PROC_BIND": "close"}
        warmup = int(device == "cuda")
        if warmup:
            tune = work / "tune"
            tune.mkdir()
            env.update(QUDA_RESOURCE_PATH=str(tune), QUDA_PROFILE_OUTPUT_BASE=str(tune / "profile"))
        samples, totals, iterations, plaquettes, warm_times = [], [], [], [], []
        with (output / "benchmark.log").open("w") as log:
            for index in range(warmup + REPETITIONS[device]):
                done = timed_run("benchmark_execution_seconds", bench, cwd=work, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                log.write(f"### {'warmup' if index < warmup else 'measured'} {index}\n{done.stdout}")
                done.check_returncode()
                seconds, total, iters, plaq = parse_run(done.stdout)
                if not all(math.isfinite(t) and t > 0 for t in (seconds, total)):
                    raise ValueError(f"unexpected MILC benchmark timing: trajectory={seconds}, total={total}")
                if device == "cuda":
                    if "Using device" not in done.stdout:
                        raise RuntimeError("QUDA did not use the GPU")
                    # MILC's total_iters stays at zero when QUDA supplies the solver.
                    iters = sum(int(n) for n in re.findall(r"^CONGRAD5: .* iters = (\d+)", done.stdout, re.M))
                if index < warmup:
                    warm_times.append(seconds)
                    continue
                samples.append(seconds)
                totals.append(total)
                iterations.append(iters)
                plaquettes.append(plaq)
        mean = statistics.mean(samples)
        result = {"backends": device.upper(), "n_threads": threads, "steps": STEPS, "lattice": f"{lattice}^4",
                  "samples_trajectory_seconds": samples, "samples_total_seconds": totals,
                  "cg_iterations": iterations, "plaquettes": plaquettes, "avg_trajectory_seconds": mean,
                  "stddev_trajectory_seconds": statistics.stdev(samples) if len(samples) > 1 else 0.0,
                  "avg_trajectories_per_second": 1 / mean}
        if device == "cuda":
            shutil.copyfile(work / "tune" / "tunecache.tsv", output / "tunecache.tsv")
            result["warmup_trajectory_seconds"] = warm_times
        score = performance([result])
        if not math.isfinite(score) or score <= 0:
            raise ValueError("benchmark performance must be positive and finite")
        record.update(status="completed", performance=score,
                      benchmark_wall_seconds=timings["benchmark_execution_seconds"], **timings)
        write_json(output / "build.json", record)
        write_json(output / "benchmark.json", [result])
        return score
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError) as error:
        record.pop("performance", None)
        record.update(status="failed", error=str(error), **timings)
        write_json(output / "build.json", record)
        raise RuntimeError(f"build/benchmark failed; see {output}: {error}") from error
    finally:
        if quda := record.get("quda"):
            target = Path(quda["install"]).parent
            if not context["quda_reuse"] or not (target / "quda-build.json").is_file():
                shutil.rmtree(target, ignore_errors=True)
