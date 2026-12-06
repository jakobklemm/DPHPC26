#!/usr/bin/env python3

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

for candidate in (Path(__file__).resolve().parent.parent, Path("/workspace")):
    if (candidate / "ml").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ml import live_llama
from ml.active_sampling import DEFAULT_INITIAL, seeded
from ml.live import run_session
from ml.load import app_options, load_table, sampling_values
from ml.models import MODEL_TYPES
from ml.models.common import BaseModel
from ml.models.gaussian_process import reset_warning_log
from ml.search import SEARCH_SEED
from ml.system import discover

SAMPLER_DIR = Path(os.environ.get("SAMPLER_DIR", "/opt/sampler"))
LLAMA_SOURCE = Path(os.environ.get("LLAMA_SOURCE", "/opt/llama.cpp"))
GGUF_DIR = Path(os.environ.get("LLAMA_GGUF_DIR", "/opt/gguf"))
WORKDIR = Path(os.environ.get("WORKDIR", "/var/tmp/dphpc-work"))
DEVICE = os.environ.get("ACTIVE_SAMPLING_DEVICE", "cpu")
DEFAULT_STEPS = int(os.environ.get("ACTIVE_SAMPLING_STEPS", "25"))
DEFAULT_OUTPUT = os.environ.get("OUTPUT_DIR", "/data")


def prepare(argv):
    parser = argparse.ArgumentParser(description="Generate pretrained weights and flag space for the image.")
    parser.add_argument("--model", choices=MODEL_TYPES, required=True)
    parser.add_argument("--pretrained", choices=["none"] + [n for n in MODEL_TYPES if n != "random"], required=True)
    parser.add_argument("--arch", help="Target CPU architecture (e.g. amd64, arm64)")
    parser.add_argument("--seed", type=int, default=SEARCH_SEED)
    parser.add_argument("--exclude", metavar="REGEX",
                        help="Exclude runs whose path, platform, or GPU matches REGEX (case-insensitive)")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.model == "random" and args.pretrained != "none":
        parser.error("random sampling cannot correct a historical model")
    exclude = args.exclude or None
    if exclude is not None:
        try:
            re.compile(exclude, re.IGNORECASE)
        except re.error as error:
            parser.error(f"invalid --exclude regex: {error}")

    reset_warning_log()
    runs = app_options(load_table(args.data, live_llama.APPLICATION, skip_invalid_json=True, exclude=exclude))
    args.output.mkdir(parents=True, exist_ok=True)

    space = sampling_values(runs, {"cpu_arch": args.arch} if args.arch else None)
    (args.output / "space.json").write_text(json.dumps(space, indent=2, sort_keys=True) + "\n")

    pretrained_file = None
    if args.pretrained != "none":
        model = seeded(args.pretrained, args.seed)().fit(runs)
        pretrained_file = "pretrained.joblib"
        model.save(args.output / pretrained_file)

    config = {
        "model": args.model,
        "pretrained": args.pretrained,
        "pretrained_file": pretrained_file,
        "space_file": "space.json",
        "exclude": exclude,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Prepared llama.cpp sampler: model={args.model}, pretrained={args.pretrained}, "
          f"arch={args.arch or 'all'}, exclude={exclude or 'none'}, "
          f"{len(runs)} builds across {runs['platform'].nunique()} platforms")


def run(argv):
    cfg = json.loads((SAMPLER_DIR / "config.json").read_text())
    gpu_flag = "--gpus all " if DEVICE == "cuda" else ""
    exclude_line = f"  exclude:    {cfg['exclude']}\n" if cfg.get("exclude") else ""
    parser = argparse.ArgumentParser(
        prog="sample",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            f"Active sampling container for llama.cpp\n"
            f"  device:     {DEVICE}\n"
            f"  model:      {cfg['model']} (default from config.json; override with --model)\n"
            f"  pretrained: {cfg['pretrained']}\n"
            f"{exclude_line}\n"
            f"Usage:\n"
            f"  docker run --rm {gpu_flag}-v ./out:/data <image> [options]"
        ),
    )
    parser.add_argument("--model", choices=MODEL_TYPES, default=cfg["model"],
                        help=f"Local active-sampling model (default: {cfg['model']})")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS,
                        help=f"Number of builds to benchmark (2-25, default: {DEFAULT_STEPS})")
    parser.add_argument("--initial", type=int, default=DEFAULT_INITIAL,
                        help=f"Startup builds before the local model takes over (default: {DEFAULT_INITIAL})")
    parser.add_argument("--seed", type=int, default=SEARCH_SEED,
                        help=f"Random seed (default: {SEARCH_SEED})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help=f"Directory for session results (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args(argv)

    if args.model == "random" and (cfg.get("pretrained_file") or cfg.get("pretrained") not in (None, "none")):
        parser.error("random sampling cannot correct a historical model")

    if DEVICE == "cuda":
        if not shutil.which("nvidia-smi") or subprocess.run(
            ["nvidia-smi", "-L"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode != 0:
            sys.exit("error: no NVIDIA GPU detected in container; run with --gpus all")

    WORKDIR.mkdir(parents=True, exist_ok=True)
    gguf_link = WORKDIR / "gguf"
    if not gguf_link.exists():
        gguf_link.symlink_to(GGUF_DIR)

    values = json.loads((SAMPLER_DIR / cfg["space_file"]).read_text())
    pretrained = BaseModel.load(SAMPLER_DIR / cfg["pretrained_file"]) if cfg["pretrained_file"] else None
    model_type = None if args.model == "random" else seeded(args.model, args.seed)   # as ml.main active-sampling

    reset_warning_log()
    run_session(
        live_llama,
        model_type,
        discover(),
        table=None,
        pretrain=lambda _platform: pretrained,
        steps=args.steps,
        initial=args.initial,
        seed=args.seed,
        device=DEVICE,
        workdir=WORKDIR,
        output=args.output,
        values=values,
        settings={
            "model": args.model,
            "pretrained": cfg["pretrained"],
            **({"exclude": cfg["exclude"]} if cfg.get("exclude") else {}),
            "steps": args.steps,
            "initial": args.initial,
            "seed": args.seed,
            "device": DEVICE,
        },
        options={"source": str(LLAMA_SOURCE)},
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        prepare(sys.argv[2:])
    else:
        run(sys.argv[1:])
