#!/usr/bin/env python3
"""Submit and run llama.cpp baseline benchmarks via Slurm on the ETH student cluster."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

_baselines_dir = (
    Path(os.environ["REPO_DIR"]) / "baselines"
    if os.environ.get("REPO_DIR")
    else Path(__file__).resolve().parent
)
sys.path.insert(0, str(_baselines_dir))

from llama_common import build_and_bench, die, locate_repo_dir, validate_mode_args

SLURM_DEVICES = {
    "1080ti": ("1080 Ti", "x86_64", "cuda/12.8", "/cluster/data/cuda/x86_64/12.8", "LLVM-22.1.8-Linux-X64", "bin", "x86_64-unknown-linux-gnu"),
    "2080ti": ("2080 Ti", "x86_64", "cuda/12.8", "/cluster/data/cuda/x86_64/12.8", "LLVM-22.1.8-Linux-X64", "bin", "x86_64-unknown-linux-gnu"),
    "5060ti": ("5060 Ti", "x86_64", "cuda/12.8", "/cluster/data/cuda/x86_64/12.8", "LLVM-22.1.8-Linux-X64", "bin", "x86_64-unknown-linux-gnu"),
    "gb10": ("GB10", "aarch64", "cuda/13.1", "/cluster/data/cuda/aarch64/13.1.1", "LLVM-22.1.8-Linux-ARM64", "arm-bin", "aarch64-unknown-linux-gnu"),
}


def setup_cluster_env(device: str) -> None:
    expected_gpu, expected_arch, cuda_mod, cuda_home, llvm_name, tools_sub, libomp_arch = SLURM_DEVICES[device]
    actual_arch = os.uname().machine
    if actual_arch != expected_arch:
        die(f"device '{device}' expects arch '{expected_arch}', got '{actual_arch}'")

    if Path("/etc/profile.d/modules.sh").is_file():
        res = subprocess.run(
            ["bash", "-c", f"source /etc/profile.d/modules.sh && module load {cuda_mod} && env -0"],
            check=True,
            capture_output=True,
        )
        for entry in res.stdout.split(b"\0"):
            if b"=" in entry:
                k, v = entry.split(b"=", 1)
                os.environ[k.decode()] = v.decode()

    llvm_dir = f"/scratch/users/tlemagnan/clang-cuda-test/{llvm_name}"
    tools_dir = f"/scratch/users/tlemagnan/milc-campaign/{tools_sub}"
    os.environ["CUDA_HOME"] = cuda_home
    os.environ["CUDAToolkit_ROOT"] = cuda_home
    os.environ["CUDACXX"] = f"{cuda_home}/bin/nvcc"
    os.environ["PATH"] = f"{llvm_dir}/bin:{tools_dir}:{os.environ.get('PATH', '')}"
    ld_prev = os.environ.get("LD_LIBRARY_PATH", "")
    ld_new = f"{cuda_home}/lib64:{llvm_dir}/lib/{libomp_arch}"
    os.environ["LD_LIBRARY_PATH"] = f"{ld_new}:{ld_prev}" if ld_prev else ld_new

    gpu_out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    if expected_gpu not in gpu_out:
        die(f"allocated GPU does not match '{expected_gpu}' (got: {gpu_out.strip()})")

    if device == "gb10" and Path("/usr/bin/drop-caches").is_file():
        subprocess.run(["/usr/bin/drop-caches"], check=False, stderr=subprocess.DEVNULL)


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit and run llama.cpp baselines via Slurm.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--baseline", action="store_true", help="Official llama.cpp default build")
    mode_group.add_argument("--custom", action="store_true", help="Exact flags from --config (llm_baseline JSON)")

    parser.add_argument("--device", required=True, choices=tuple(SLURM_DEVICES), help="Cluster GPU device")
    parser.add_argument("--model", required=True, help="Path to GGUF model file")
    parser.add_argument("--config", help="Path to llm_baseline JSON file or inline JSON (required with --custom)")
    parser.add_argument("--workdir", help="Working directory for llama.cpp build")
    parser.add_argument("--account", default=os.environ.get("ACCOUNT", "dphpc"), help="Slurm account")
    parser.add_argument("--time", default="02:00:00", help="Slurm time limit")
    parser.add_argument("--log-dir", default=f"/scratch/users/{os.environ.get('USER', 'user')}/baselines/logs")
    parser.add_argument("--dry-run", action="store_true", help="Print sbatch command without submitting")
    parser.add_argument("--run-in-allocation", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    repo_dir = locate_repo_dir()
    cfg = validate_mode_args(args.baseline, args.custom, args.config)

    if not args.run_in_allocation:
        forward = [
            "--baseline" if args.baseline else "--custom",
            "--device", args.device,
            "--model", args.model,
            "--run-in-allocation",
        ]
        if args.config:
            forward.extend(["--config", json.dumps({"config": cfg}, separators=(",", ":"))])
        if args.workdir:
            forward.extend(["--workdir", args.workdir])

        sbatch_cmd = [
            "sbatch",
            f"--account={args.account}",
            f"--gpus={args.device}:1",
            f"--time={args.time}",
            f"--job-name=baseline-llama-{args.device}",
            f"--output={args.log_dir}/baseline-llama-{args.device}-%j.out",
            f"--export=ALL,REPO_DIR={repo_dir}",
            str(repo_dir / "baselines" / "baselines_llama_slurm.py"),
            *forward,
        ]
        if args.dry_run:
            print(shlex.join(sbatch_cmd))
            return 0
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        os.execvp("sbatch", sbatch_cmd)

    setup_cluster_env(args.device)
    return build_and_bench(
        repo_dir=repo_dir,
        model_path=Path(args.model),
        cfg=cfg,
        default_cuda=True,
        workdir=args.workdir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
