#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

from llama_common import build_and_bench, locate_repo_dir, validate_mode_args


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and benchmark llama.cpp baselines locally.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--baseline", action="store_true", help="Official llama.cpp default build")
    mode_group.add_argument("--custom", action="store_true", help="Exact flags from --config (llm_baseline JSON)")

    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu", help="Backend to run on (default: cpu)")
    parser.add_argument("--model", required=True, help="Path to GGUF model file")
    parser.add_argument("--config", help="Path to llm_baseline JSON file or inline JSON (required with --custom)")
    parser.add_argument("--workdir", help="Working directory for llama.cpp build")
    args = parser.parse_args()

    repo_dir = locate_repo_dir()
    cfg = validate_mode_args(args.baseline, args.custom, args.config)
    return build_and_bench(
        repo_dir=repo_dir,
        model_path=Path(args.model),
        cfg=cfg,
        default_cuda=(args.device == "gpu"),
        workdir=args.workdir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
