import json
import os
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
    print("could not locate repository root containing llama/clang-cuda.patch; set REPO_DIR")
    raise SystemExit(1)


def load_config_json(spec: str) -> dict[str, object]:
    path = Path(spec)
    raw = path.read_text(encoding="utf-8") if path.is_file() else spec
    try:
        data = json.loads(raw)
    except Exception as e:
        print(f"invalid --config JSON: {e}")
        raise SystemExit(1)

    cfg = data.get("config", data)
    return cfg


def validate_mode_args(baseline: bool, custom: bool, config: str | None) -> dict[str, object]:
    assert baseline or config
    assert (not custom) or config
    return load_config_json(config) if config else {}


def prepare_llama_source(llama_dir: Path, patch_file: Path) -> None:
    if llama_dir.exists():
        if subprocess.check_output(["git", "-C", str(llama_dir), "status", "--porcelain"], text=True).strip():
            rev = subprocess.run(
                ["git", "-C", str(llama_dir), "apply", "--reverse", "--check", str(patch_file)],
                capture_output=True,
            )
            assert rev.returncode == 0
        else:
            subprocess.run(["git", "-C", str(llama_dir), "apply", str(patch_file)], check=True)
    else:
        subprocess.run(["git", "init", "-q", str(llama_dir)], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "remote", "add", "origin", LLAMA_REPO], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "fetch", "--depth", "1", "origin", LLAMA_COMMIT], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "checkout", "--detach", LLAMA_COMMIT], check=True)
        subprocess.run(["git", "-C", str(llama_dir), "apply", str(patch_file)], check=True)

def build_and_bench(
    *,
    repo_dir: Path,
    model_path: Path,
    cfg: dict[str, object],
    default_cuda: bool,
    workdir: str | None,
) -> int:
    if not model_path.is_file():
        print("model not found")
        raise SystemExit(1)

    tmp_ctx = None if workdir else tempfile.TemporaryDirectory()
    work_dir = Path(workdir).resolve() if workdir else Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        llama_dir = work_dir / "llama.cpp"
        build_dir = llama_dir / "build"
        prepare_llama_source(llama_dir, repo_dir / "llama" / "clang-cuda.patch")

        cmake_args = [
            f"-D{k}={'ON' if v is True else 'OFF' if v is False else v}"
            for k, v in cfg.items()
        ]
        if "GGML_CUDA" in cfg:
            use_cuda = cfg["GGML_CUDA"] is True or str(cfg["GGML_CUDA"]).upper() in {"1", "ON", "TRUE"}
        else:
            use_cuda = default_cuda
            if use_cuda:
                cmake_args.append("-DGGML_CUDA=ON")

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
