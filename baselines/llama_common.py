"""Shared helpers for llama.cpp baseline builds and benchmarks."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

LLAMA_COMMIT = "922f53ed33365630999867c218fefef9a3d9fd22"
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"


def locate_repo_dir() -> Path:
    candidates = [
        os.environ.get("REPO_DIR", ""),
        str(Path(__file__).resolve().parent.parent),
        os.environ.get("SLURM_SUBMIT_DIR", ""),
        f"/scratch/users/{os.environ.get('USER', '')}/dphpc26",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "llama" / "clang-cuda.patch").is_file():
            return Path(candidate).resolve()
    raise SystemExit("could not locate repository root containing llama/clang-cuda.patch; set REPO_DIR")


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
                f"--config key {k!r} has nested {type(v).__name__}; expected a build config JSON, not a hardware description"
            )
    return cfg


def validate_mode_args(baseline: bool, custom: bool, config: str | None) -> dict[str, object]:
    if baseline and config:
        raise SystemExit("--baseline cannot be combined with --config")
    if custom and not config:
        raise SystemExit("--custom requires --config")
    return load_config_json(config) if config else {}


def prepare_llama_source(llama_dir: Path, patch_file: Path) -> None:
    if llama_dir.exists():
        head = subprocess.check_output(["git", "-C", str(llama_dir), "rev-parse", "HEAD"], text=True).strip()
        if head != LLAMA_COMMIT:
            raise SystemExit(f"Existing llama.cpp checkout is not at {LLAMA_COMMIT}")
        if subprocess.check_output(["git", "-C", str(llama_dir), "status", "--porcelain"], text=True).strip():
            rev = subprocess.run(
                ["git", "-C", str(llama_dir), "apply", "--reverse", "--check", str(patch_file)],
                capture_output=True,
            )
            if rev.returncode != 0:
                raise SystemExit("Existing llama.cpp checkout has local changes")
        else:
            subprocess.run(["git", "-C", str(llama_dir), "apply", str(patch_file)], check=True)
    else:
        subprocess.run(["git", "init", "-q", str(llama_dir)], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "remote", "add", "origin", LLAMA_REPO], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "fetch", "--depth", "1", "origin", LLAMA_COMMIT], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "checkout", "--detach", LLAMA_COMMIT], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "apply", str(patch_file)], check=True)

    cmake_txt = (llama_dir / "ggml" / "src" / "ggml-cuda" / "CMakeLists.txt").read_text(encoding="utf-8")
    if 'CMAKE_CUDA_COMPILER_ID STREQUAL "Clang"' not in cmake_txt:
        raise SystemExit("clang-cuda.patch verification failed")


def _detect_cuda_root() -> Path:
    env_root = os.environ.get("CUDAToolkit_ROOT") or os.environ.get("CUDA_HOME")
    if env_root:
        return Path(env_root)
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

    if "CMAKE_CUDA_FLAGS_RELEASE" not in cfg:
        forwarded = next(
            (str(cfg[k]) for k in ("CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CXX_FLAGS", "CMAKE_C_FLAGS_RELEASE", "CMAKE_C_FLAGS") if k in cfg and cfg[k]),
            "",
        )
        if forwarded:
            tokens = forwarded.split()
            prefix = [] if any(t.startswith("-O") for t in tokens) else ["-O3"]
            if "-DNDEBUG" not in tokens:
                prefix.append("-DNDEBUG")
            args.append(f"-DCMAKE_CUDA_FLAGS_RELEASE={' '.join([*prefix, *tokens])}")

    return args


def build_and_bench(
    *,
    repo_dir: Path,
    model_path: Path,
    cfg: dict[str, object],
    default_cuda: bool,
    workdir: str | None,
) -> int:
    if not model_path.is_file() or model_path.stat().st_size == 0:
        raise SystemExit(f"model file not found or empty: {model_path}")

    tmp_ctx = None if workdir else tempfile.TemporaryDirectory()
    work_dir = Path(workdir).resolve() if workdir else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        llama_dir = work_dir / "llama.cpp"
        build_dir = llama_dir / "build"
        prepare_llama_source(llama_dir, repo_dir / "llama" / "clang-cuda.patch")

        if "GGML_CUDA" in cfg:
            use_cuda = cfg["GGML_CUDA"] is True or str(cfg["GGML_CUDA"]).upper() in {"1", "ON", "TRUE"}
        else:
            use_cuda = default_cuda

        handled_cuda_keys = {
            "CMAKE_C_COMPILER",
            "CMAKE_CXX_COMPILER",
            "CMAKE_CUDA_COMPILER",
            "CUDAToolkit_ROOT",
            "CMAKE_CUDA_ARCHITECTURES",
            "CMAKE_CUDA_FLAGS",
        }

        cmake_args: list[str] = []
        for k, v in cfg.items():
            if use_cuda and k in handled_cuda_keys:
                continue
            cmake_args.append(f"-D{k}={'ON' if v is True else 'OFF' if v is False else v}")

        if use_cuda:
            if "GGML_CUDA" not in cfg:
                cmake_args.append("-DGGML_CUDA=ON")
            cmake_args.extend(_clang_cuda_args(cfg))

        (build_dir / "CMakeCache.txt").unlink(missing_ok=True)
        shutil.rmtree(build_dir / "CMakeFiles", ignore_errors=True)

        subprocess.run(["cmake", "-S", str(llama_dir), "-B", str(build_dir), *cmake_args], check=True)
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--config", "Release", "--target", "llama-bench", "--parallel"],
            check=True,
        )

        threads = str(len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else str(os.cpu_count() or 1)
        subprocess.run(
            [
                str(build_dir / "bin" / "llama-bench"),
                "-m", str(model_path),
                "-ngl", "99" if use_cuda else "0",
                "-t", threads,
                "-p", "512", "-n", "128", "-r", "3", "-o", "json",
            ],
            check=True,
        )
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
