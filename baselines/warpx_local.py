#!/usr/bin/env python3
"""Build and benchmark WarpX baselines locally or inside the WarpX Docker container.

Modes:
  --baseline  Official WarpX generally recommended/default CMake options
  --custom    Exact flags from --config (llm_baseline/GPT_6.2_Medium/warpx JSON)

Metric as in the campaigns (ml/live_warpx.py): the WarpX::Evolve() time of AMReX's tiny profiler, mean over the
repetitions. The profiler is AMReX's default and on in every campaign build, so --custom forces
AMReX_TINY_PROFILE=ON when a config turns it off (recorded as "forced_options"); without it there is no Evolve()
time and the total time would include the initialisation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WARPX_REPO = "https://github.com/BLAST-WarpX/warpx.git"
WARPX_COMMIT = "2bb8b5011038e16901afd7383e67a2ea1184ccb6"
AMREX_REPO = "https://github.com/AMReX-Codes/amrex.git"
AMREX_COMMIT = "64a828cfcb32adf20607ac8137ab9959ae6b9cb2"
PICSAR_REPO = "https://github.com/ECP-WarpX/picsar.git"
PICSAR_COMMIT = "9eea6a765436e49d8334592126ddbee5ace3627f"

STEPS = 20
REPETITIONS = 3
PARTICLES = 64 ** 3 * 8


def locate_repo_dir() -> Path | None:
    candidates = [
        os.environ.get("REPO_DIR", ""),
        str(Path(__file__).resolve().parent.parent),
        "/workspace",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "warpx" / "inputs_bench_3d").is_file():
            return Path(candidate).resolve()
    return None


def load_config_json(spec: str) -> dict[str, object]:
    if spec.lstrip().startswith("{"):
        raw = spec
    else:
        path = Path(spec)
        if not path.is_file():
            raise SystemExit(f"--config file not found: {spec}")
        raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid --config JSON: {exc}")
    if not isinstance(data, dict):
        raise SystemExit("--config JSON must be an object")
    cfg = data.get("config", data)
    if not isinstance(cfg, dict):
        raise SystemExit("--config 'config' field must be an object")
    for k, v in cfg.items():
        if isinstance(v, (dict, list)):
            raise SystemExit(
                f"--config key {k!r} has nested {type(v).__name__}; expected a build config JSON"
            )
    return cfg


def validate_mode_args(baseline: bool, custom: bool, config: str | None) -> dict[str, object]:
    if baseline and config:
        raise SystemExit("--baseline cannot be combined with --config")
    if custom and not config:
        raise SystemExit("--custom requires --config")
    return load_config_json(config) if config else {}


def _clone_pinned(dest: Path, repo: str, commit: str) -> None:
    if (dest / "CMakeLists.txt").is_file() or dest.is_dir() and any(dest.iterdir()):
        return
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", repo, commit], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], check=True)


def prepare_sources(
    work_dir: Path,
    source_arg: str | None,
    amrex_arg: str | None,
    picsar_arg: str | None,
) -> tuple[Path, Path | None, Path | None]:
    warpx_env = source_arg or os.environ.get("WARPX_SRC")
    if warpx_env:
        warpx_src = Path(warpx_env).expanduser().resolve()
        if not (warpx_src / "CMakeLists.txt").is_file():
            raise SystemExit(f"WarpX source tree missing: {warpx_src}")
    else:
        warpx_src = work_dir / "warpx-src"
        _clone_pinned(warpx_src, WARPX_REPO, WARPX_COMMIT)

    amrex_env = amrex_arg or os.environ.get("AMREX_SRC")
    amrex_src = Path(amrex_env).expanduser().resolve() if amrex_env else None
    if amrex_src is None and not warpx_env:
        amrex_src = work_dir / "amrex"
        _clone_pinned(amrex_src, AMREX_REPO, AMREX_COMMIT)
    elif amrex_src is not None and not (amrex_src / "CMakeLists.txt").is_file():
        raise SystemExit(f"AMReX source tree missing: {amrex_src}")

    picsar_env = picsar_arg or os.environ.get("PICSAR_SRC")
    picsar_src = Path(picsar_env).expanduser().resolve() if picsar_env else None
    if picsar_src is None and not warpx_env:
        picsar_src = work_dir / "picsar"
        _clone_pinned(picsar_src, PICSAR_REPO, PICSAR_COMMIT)
    elif picsar_src is not None and not picsar_src.is_dir():
        raise SystemExit(f"PICSAR source tree missing: {picsar_src}")

    return warpx_src, amrex_src, picsar_src


def _detect_cuda_root() -> Path:
    env_root = os.environ.get("CUDAToolkit_ROOT") or os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_root:
        return Path(env_root).expanduser().resolve()
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise SystemExit("nvcc or CUDA_HOME/CUDAToolkit_ROOT is required to locate the CUDA toolkit")
    return Path(nvcc).resolve().parent.parent


def _detect_cuda_arch() -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        text=True,
    )
    arch = out.strip().splitlines()[0].replace(".", "")
    if not re.fullmatch(r"[0-9]+", arch):
        raise SystemExit(f"could not detect CUDA compute capability (got {out!r})")
    return arch


def _clang_cuda_args(cfg: dict[str, object]) -> list[str]:
    """Build CMake arguments so clang++ compiles CUDA device code with the right arch and flags."""
    clang = shutil.which("clang")
    clangxx = shutil.which("clang++")
    if not clang or not clangxx:
        raise SystemExit("clang and clang++ are required for clang-CUDA builds")

    cuda_root = _detect_cuda_root()

    raw_arch = str(cfg.get("CMAKE_CUDA_ARCHITECTURES", "")).split(";")[0].strip()
    if not raw_arch:
        raw_arch = _detect_cuda_arch()
    sm_arch = re.sub(r"-(real|virtual)$", "", raw_arch)
    if re.fullmatch(r"12[0-9]", sm_arch):
        sm_arch += "a"

    cuda_flags = [
        f"--cuda-path={cuda_root}",
        f"--cuda-gpu-arch=sm_{sm_arch}",
        "--no-offload-new-driver",
        "-Wno-unknown-cuda-version",
    ]
    cccl_dir = cuda_root / "include" / "cccl"
    if cccl_dir.is_dir():
        cuda_flags.append(f"-I{cccl_dir}")
    if "CMAKE_CUDA_FLAGS" in cfg and cfg["CMAKE_CUDA_FLAGS"]:
        cuda_flags.append(str(cfg["CMAKE_CUDA_FLAGS"]))

    args = [
        f"-DCMAKE_C_COMPILER={cfg.get('CMAKE_C_COMPILER', clang)}",
        f"-DCMAKE_CXX_COMPILER={cfg.get('CMAKE_CXX_COMPILER', clangxx)}",
        f"-DCMAKE_CUDA_COMPILER={clangxx}",
        f"-DCUDAToolkit_ROOT={cuda_root}",
        f"-DCMAKE_CUDA_ARCHITECTURES={cfg.get('CMAKE_CUDA_ARCHITECTURES', raw_arch)}",
        f"-DCMAKE_CUDA_FLAGS={' '.join(cuda_flags)}",
    ]

    if "CMAKE_CUDA_FLAGS_RELEASE" in cfg and cfg["CMAKE_CUDA_FLAGS_RELEASE"]:
        args.append(f"-DCMAKE_CUDA_FLAGS_RELEASE={cfg['CMAKE_CUDA_FLAGS_RELEASE']}")
    else:
        forwarded = next(
            (
                str(cfg[k])
                for k in ("CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CXX_FLAGS", "CMAKE_C_FLAGS_RELEASE", "CMAKE_C_FLAGS")
                if k in cfg and cfg[k]
            ),
            "",
        )
        if forwarded:
            tokens = forwarded.split()
            prefix = [] if any(t.startswith("-O") for t in tokens) else ["-O3"]
            if "-DNDEBUG" not in tokens:
                prefix.append("-DNDEBUG")
            args.append(f"-DCMAKE_CUDA_FLAGS_RELEASE={' '.join([*prefix, *tokens])}")

    return args


def build_cmake_args(
    *,
    cfg: dict[str, object],
    baseline: bool,
    default_cuda: bool,
    precision: str,
    amrex_src: Path | None,
    picsar_src: Path | None,
) -> tuple[list[str], bool]:
    """Construct CMake configuration arguments for either --baseline or --custom mode."""
    cmake_args: list[str] = []

    warpx_precision = "SINGLE" if precision == "single" else "DOUBLE"

    if amrex_src is not None:
        cmake_args.append(f"-DWarpX_amrex_src={amrex_src}")
    if picsar_src is not None:
        cmake_args.append(f"-DWarpX_picsar_src={picsar_src}")

    if baseline:
        # Generally recommended WarpX defaults from official documentation:
        # Release build, 3D geometry, OMP (CPU) or CUDA (GPU), single-node (MPI=OFF),
        # and offline/no-output dependencies disabled (OPENPMD=OFF, FFT=OFF, TESTING=OFF).
        use_cuda = default_cuda
        baseline_flags = {
            "CMAKE_BUILD_TYPE": "Release",
            "CMAKE_C_COMPILER": "clang",
            "CMAKE_CXX_COMPILER": "clang++",
            "WarpX_DIMS": "3",
            "WarpX_COMPUTE": "CUDA" if use_cuda else "OMP",
            "WarpX_MPI": "OFF",
            "WarpX_OPENPMD": "OFF",
            "WarpX_FFT": "OFF",
            "WarpX_CCACHE": "OFF",
            "BUILD_TESTING": "OFF",
        }
        for k, v in baseline_flags.items():
            if use_cuda and k in {"CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER"}:
                continue
            cmake_args.append(f"-D{k}={v}")
        cmake_args.append(f"-DWarpX_PRECISION={warpx_precision}")
        cmake_args.append(f"-DWarpX_PARTICLE_PRECISION={warpx_precision}")
        if use_cuda:
            cmake_args.extend(_clang_cuda_args({}))
    else:
        compute = str(cfg.get("WarpX_COMPUTE", "")).upper()
        use_cuda = compute == "CUDA" or (not compute and default_cuda)

        handled_cuda_keys = {
            "CMAKE_C_COMPILER",
            "CMAKE_CXX_COMPILER",
            "CMAKE_CUDA_COMPILER",
            "CMAKE_CUDA_HOST_COMPILER",
            "CUDAToolkit_ROOT",
            "CMAKE_CUDA_ARCHITECTURES",
            "CMAKE_CUDA_FLAGS",
            "CMAKE_CUDA_FLAGS_RELEASE",
        }

        for k, v in cfg.items():
            if use_cuda and k in handled_cuda_keys:
                continue
            if k == "AMReX_TINY_PROFILE":
                continue
            if k in ("WarpX_PRECISION", "WarpX_PARTICLE_PRECISION"):
                continue
            cmake_args.append(f"-D{k}={'ON' if v is True else 'OFF' if v is False else v}")

        cmake_args.append(f"-DWarpX_PRECISION={warpx_precision}")
        cmake_args.append(f"-DWarpX_PARTICLE_PRECISION={warpx_precision}")

        if use_cuda:
            if "WarpX_COMPUTE" not in cfg:
                cmake_args.append("-DWarpX_COMPUTE=CUDA")
            cmake_args.extend(_clang_cuda_args(cfg))

        if "WarpX_CCACHE" not in cfg:
            cmake_args.append("-DWarpX_CCACHE=OFF")
        cmake_args.append("-DAMReX_TINY_PROFILE=ON")

    if shutil.which("lld") and "CMAKE_EXE_LINKER_FLAGS" not in cfg:
        cmake_args.append("-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld")
    if shutil.which("lld") and "CMAKE_SHARED_LINKER_FLAGS" not in cfg:
        cmake_args.append("-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld")

    return cmake_args, use_cuda


def parse_warpx_output(text: str) -> tuple[int | None, float | None, float | None]:
    step_matches = re.findall(r"^STEP (\d+) ends", text, re.M)
    total_match = re.search(r"^Total Time\s*:\s*([\d.eE+-]+)", text, re.M)
    region_match = re.search(
        r"^WarpX::Evolve\(\)\s+\d+\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",
        text.split("Incl. Min")[-1],
        re.M,
    )
    steps = int(step_matches[-1]) if step_matches else None
    total = float(total_match[1]) if total_match else None
    evolve = float(region_match[2]) if region_match else None
    return steps, total, evolve


def build_and_bench(
    *,
    baseline: bool,
    cfg: dict[str, object],
    default_cuda: bool,
    precision: str,
    workdir: str | None,
    source: str | None,
    amrex: str | None,
    picsar: str | None,
    input_path: Path,
    workers: int,
    threads: int,
    reps: int,
    steps: int,
    dry_run: bool,
) -> int:
    if not input_path.is_file():
        raise SystemExit(f"WarpX benchmark input not found: {input_path}")

    tmp_ctx = None if workdir else tempfile.TemporaryDirectory()
    work_dir = Path(workdir).resolve() if workdir else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        warpx_src, amrex_src, picsar_src = prepare_sources(work_dir, source, amrex, picsar)
        build_dir = work_dir / "build"

        cmake_args, use_cuda = build_cmake_args(
            cfg=cfg,
            baseline=baseline,
            default_cuda=default_cuda,
            precision=precision,
            amrex_src=amrex_src,
            picsar_src=picsar_src,
        )

        generator = ["-G", "Ninja"] if shutil.which("ninja") else []
        configure_cmd = ["cmake", *generator, "-S", str(warpx_src), "-B", str(build_dir), *cmake_args]
        compile_cmd = ["cmake", "--build", str(build_dir), "--target", "app_3d", "-j", str(workers)]
        binary_path = build_dir / "bin" / "warpx.3d"
        bench_cmd = [str(binary_path), str(input_path), f"max_step={steps}"]

        if dry_run:
            print(json.dumps({
                "mode": "baseline" if baseline else "custom",
                "device": "cuda" if use_cuda else "cpu",
                "precision": precision,
                "configure_command": shlex.join(configure_cmd),
                "compile_command": shlex.join(compile_cmd),
                "benchmark_command": shlex.join(bench_cmd),
            }, indent=2))
            return 0

        if build_dir.exists():
            shutil.rmtree(build_dir)

        t0 = time.perf_counter()
        subprocess.run(configure_cmd, check=True)
        configure_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        subprocess.run(compile_cmd, check=True)
        compile_seconds = time.perf_counter() - t1

        if not binary_path.is_file():
            raise SystemExit(f"Expected WarpX binary not found: {binary_path}")

        run_dir = build_dir / "run"
        run_dir.mkdir(parents=True, exist_ok=True)

        compute_mode = str(cfg.get("WarpX_COMPUTE", "CUDA" if use_cuda else "OMP")).upper()
        n_threads = 1 if use_cuda or compute_mode == "NOACC" else threads
        env = {
            **os.environ,
            "OMP_NUM_THREADS": str(n_threads),
            "OMP_PLACES": "cores",
            "OMP_PROC_BIND": "close",
        }

        wall_samples: list[float] = []
        total_samples: list[float] = []
        evolve_samples: list[float] = []

        for _ in range(reps):
            tb = time.perf_counter()
            done = subprocess.run(
                bench_cmd,
                cwd=run_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                check=True,
            )
            wall_samples.append(time.perf_counter() - tb)
            print(done.stdout, file=sys.stderr, flush=True)
            parsed_steps, total, evolve = parse_warpx_output(done.stdout)
            if parsed_steps != steps:
                raise SystemExit(f"Unexpected WarpX step count: {parsed_steps} != {steps}")
            if total is None or evolve is None:
                raise SystemExit("WarpX output has no Total Time or WarpX::Evolve() time (tiny profiler off?)")
            total_samples.append(total)
            evolve_samples.append(evolve)

        primary = evolve_samples
        mean_sec = statistics.mean(primary)
        result = {
            "mode": "baseline" if baseline else "custom",
            "device": "cuda" if use_cuda else "cpu",
            "compute": compute_mode,
            "precision": precision,
            "forced_options": (
                {"AMReX_TINY_PROFILE": "ON"}
                if not baseline and str(cfg.get("AMReX_TINY_PROFILE", "ON")).upper() not in ("ON", "TRUE", "1")
                else {}
            ),
            "metric": "WarpX::Evolve() seconds (tiny profiler), mean over repetitions",
            "n_threads": n_threads,
            "steps": steps,
            "particles": PARTICLES,
            "configure_seconds": configure_seconds,
            "compile_seconds": compile_seconds,
            "samples_wall_seconds": wall_samples,
            "samples_total_seconds": total_samples,
            "samples_evolve_seconds": evolve_samples,
            "avg_seconds": mean_sec,
            "stddev_seconds": statistics.stdev(primary) if len(primary) > 1 else 0.0,
            "avg_particle_steps_per_second": PARTICLES * steps / mean_sec,
        }
        print(json.dumps(result, indent=2))
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> int:
    env_device = os.environ.get("ACTIVE_SAMPLING_DEVICE", "cpu").lower()
    default_device = "cuda" if env_device in ("gpu", "cuda") else "cpu"

    parser = argparse.ArgumentParser(description="Build and benchmark WarpX baselines.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--baseline", action="store_true", help="Official WarpX generally recommended default build")
    mode_group.add_argument("--custom", action="store_true", help="Exact flags from --config (llm_baseline JSON)")

    parser.add_argument(
        "--device",
        choices=("cpu", "gpu", "cuda"),
        default=default_device,
        help=f"Backend to run on (default: {default_device})",
    )
    parser.add_argument(
        "--precision",
        choices=("single", "double"),
        default="double",
        help="Floating-point precision: single -> WarpX_PRECISION=SINGLE, double -> WarpX_PRECISION=DOUBLE (default: double)",
    )
    parser.add_argument("--config", help="Path to llm_baseline JSON file or inline JSON (required with --custom)")
    parser.add_argument("--workdir", help="Working directory for WarpX build")
    parser.add_argument("--source", help="Path to WarpX source tree (default: $WARPX_SRC or clone)")
    parser.add_argument("--amrex", help="Path to AMReX source tree (default: $AMREX_SRC or clone)")
    parser.add_argument("--picsar", help="Path to PICSAR source tree (default: $PICSAR_SRC or clone)")
    parser.add_argument("--input", help="Path to WarpX input file (default: warpx/inputs_bench_3d)")
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("WARPX_WORKERS", str(os.cpu_count() or 4))),
        help="Parallel compile jobs",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("WARPX_THREADS", str(os.cpu_count() or 8))),
        help="OpenMP threads for CPU benchmark",
    )
    parser.add_argument("--reps", type=int, default=REPETITIONS, help=f"Benchmark repetitions (default: {REPETITIONS})")
    parser.add_argument("--steps", type=int, default=STEPS, help=f"Benchmark max_step (default: {STEPS})")
    parser.add_argument("--dry-run", action="store_true", help="Print configure/build/benchmark commands and exit")
    args = parser.parse_args()

    cfg = validate_mode_args(args.baseline, args.custom, args.config)
    repo_dir = locate_repo_dir()
    if args.input:
        input_path = Path(args.input).expanduser().resolve()
    elif repo_dir is not None:
        input_path = repo_dir / "warpx" / "inputs_bench_3d"
    else:
        raise SystemExit("could not locate warpx/inputs_bench_3d; pass --input")

    return build_and_bench(
        baseline=args.baseline,
        cfg=cfg,
        default_cuda=(args.device in ("gpu", "cuda")),
        precision=args.precision,
        workdir=args.workdir,
        source=args.source,
        amrex=args.amrex,
        picsar=args.picsar,
        input_path=input_path,
        workers=args.workers,
        threads=args.threads,
        reps=args.reps,
        steps=args.steps,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
