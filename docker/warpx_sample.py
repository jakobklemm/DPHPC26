#!/usr/bin/env python3

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

for candidate in (Path(__file__).resolve().parent.parent, Path("/workspace")):
    if (candidate / "ml").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ml import live_warpx
from ml.active_sampling import DEFAULT_INITIAL, seeded
from ml.live import run_session
from ml.load import APPS, app_options, load_table, sampling_values
from ml.models import MODEL_TYPES
from ml.models.common import BaseModel
from ml.models.gaussian_process import reset_warning_log
from ml.search import SEARCH_SEED
from ml.system import discover
from ml.transfer import (
    ABSTRACT_FLAGS_VARIABLE,
    CROSS_APPLICATION_TRANSFERS,
    NOTHING_FIXED,
    TRANSFERS,
    describe_history,
    fit_pretrained,
    training_data,
)


def exclude_samples(runs, percent, seed):
    """Independently exclude each pretraining sample with probability `percent / 100`."""
    if not percent:
        return runs
    rng = np.random.default_rng(seed)
    keep = rng.random(len(runs)) >= (percent / 100.0)
    kept = runs.loc[keep].reset_index(drop=True)
    if kept.empty:
        raise ValueError(f"excluding {percent}% of {len(runs)} samples with seed {seed} left 0 samples")
    return kept


SAMPLER_DIR = Path(os.environ.get("SAMPLER_DIR", "/opt/sampler"))
WARPX_SRC = Path(os.environ.get("WARPX_SRC", "/opt/src/warpx"))
WORKDIR = Path(os.environ.get("WORKDIR", "/var/tmp/dphpc-work"))
DEVICE = os.environ.get("ACTIVE_SAMPLING_DEVICE", "cpu")
DEFAULT_STEPS = int(os.environ.get("ACTIVE_SAMPLING_STEPS", "25"))
DEFAULT_OUTPUT = os.environ.get("OUTPUT_DIR", "/data")
DEFAULT_WORKERS = int(os.environ.get("WARPX_WORKERS", str(os.cpu_count() or 4)))
DEFAULT_THREADS = int(os.environ.get("WARPX_THREADS", str(os.cpu_count() or 8)))


def _split_words(values):
    if not values:
        return []
    tokens = []
    for item in values:
        for part in re.split(r"[\s,]+", item.strip()):
            if part:
                tokens.append(part)
    return tokens


def prepare(argv):
    parser = argparse.ArgumentParser(
        description="Generate pretrained transfer-learning weights and WarpX flag space for the image."
    )
    parser.add_argument("--model", choices=MODEL_TYPES, required=True)
    parser.add_argument(
        "--pretrained",
        choices=["none"] + [n for n in MODEL_TYPES if n != "random"],
        required=True,
    )
    parser.add_argument(
        "--transfer",
        choices=TRANSFERS,
        default=NOTHING_FIXED,
        help=f"Transfer-learning regime for --pretrained (default: {NOTHING_FIXED})",
    )
    parser.add_argument(
        "--pretrain-apps",
        nargs="*",
        default=None,
        help="Training applications for cross-application transfer (default: all other apps)",
    )
    parser.add_argument(
        "--pretrain-on",
        nargs="*",
        default=None,
        help="Optional platform name substrings to include in pretraining history",
    )
    parser.add_argument(
        "--app-properties",
        default=None,
        help="Folder with one properties JSON per application (default: properties/GPT_6.2_Medium)",
    )
    parser.add_argument(
        "--abstract-flags",
        default=None,
        help="Optional folder of LLM abstract flag files (default: generic rules in ml/concepts.py)",
    )
    parser.add_argument("--arch", help="Target CPU architecture (e.g. amd64, arm64)")
    parser.add_argument("--seed", type=int, default=SEARCH_SEED)
    parser.add_argument(
        "--exclude",
        metavar="REGEX",
        help="Exclude runs whose path, platform, or GPU matches REGEX (case-insensitive)",
    )
    parser.add_argument(
        "--exclude-percent",
        type=float,
        default=0.0,
        metavar="PCT",
        help="Randomly exclude PCT%% of pretraining samples independently per sample (0-100, default: 0)",
    )
    parser.add_argument(
        "--exclude-seed",
        type=int,
        default=0,
        help="Random seed for --exclude-percent (default: 0)",
    )
    parser.add_argument(
        "--data",
        nargs="+",
        default=["warpx/results"],
        help="WarpX benchmark results for flag space (and --transfer platform)",
    )
    parser.add_argument(
        "--pretrain-data",
        nargs="*",
        default=None,
        help="Results folders/ZIPs of other applications for cross-application transfer",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.model == "random" and args.pretrained != "none":
        parser.error("random sampling cannot correct a historical model")

    if not (0.0 <= args.exclude_percent < 100.0):
        parser.error("--exclude-percent must be in [0, 100)")
    exclude = (args.exclude or "").strip() or None
    if exclude is not None:
        try:
            re.compile(exclude, re.IGNORECASE)
        except re.error as error:
            parser.error(f"invalid --exclude regex: {error}")

    pretrain_apps = _split_words(args.pretrain_apps)
    other_apps = sorted(app for app in APPS if app != live_warpx.APPLICATION)
    invalid_apps = [app for app in pretrain_apps if app not in other_apps]
    if invalid_apps:
        parser.error(
            f"invalid --pretrain-apps {invalid_apps}; choose from {other_apps}"
        )

    pretrain_on = _split_words(args.pretrain_on)
    app_properties = (args.app_properties or "").strip() or None
    abstract_flags = (args.abstract_flags or "").strip() or None
    if abstract_flags:
        if not Path(abstract_flags).is_dir():
            parser.error(f"--abstract-flags: no folder {abstract_flags}")
        os.environ[ABSTRACT_FLAGS_VARIABLE] = str(Path(abstract_flags).resolve())

    reset_warning_log()
    args.output.mkdir(parents=True, exist_ok=True)

    # Derive WarpX flag space without --exclude so excluding a platform (e.g. the only
    # measured CUDA machine) never drops valid CUDA/CPU flags from the search space.
    warpx_space_runs = app_options(
        load_table(args.data, live_warpx.APPLICATION, skip_invalid_json=True)
    )
    space = sampling_values(
        warpx_space_runs, {"cpu_arch": args.arch} if args.arch else None
    )
    (args.output / "space.json").write_text(
        json.dumps(space, indent=2, sort_keys=True) + "\n"
    )

    pretrained_file = None
    history_summary = "none"
    if args.pretrained != "none":
        model_cls = seeded(args.pretrained, args.seed)
        if args.transfer in CROSS_APPLICATION_TRANSFERS:
            pretrain_data = _split_words(args.pretrain_data) or None
            history = training_data(
                pretrain_data,
                live_warpx.APPLICATION,
                applications=pretrain_apps or None,
                exclude=exclude,
            )
            if pretrain_on:
                history = history[
                    history.platform.map(
                        lambda name: any(part.lower() in name.lower() for part in pretrain_on)
                    )
                ]
            if history.empty:
                raise ValueError(
                    "no pretraining runs left after filtering "
                    f"(transfer={args.transfer}, apps={pretrain_apps or other_apps}, "
                    f"pretrain_on={pretrain_on or 'all'}, exclude={exclude or 'none'})"
                )
            history = exclude_samples(history, args.exclude_percent, args.exclude_seed)
            model = fit_pretrained(
                args.transfer,
                model_cls,
                history,
                live_warpx.APPLICATION,
                platform="",
                properties=app_properties,
            )
            history_summary = describe_history(model) or (
                f"{len(history)} builds across {history['platform'].nunique()} platforms"
            )
        else:
            runs = app_options(
                load_table(
                    args.data,
                    live_warpx.APPLICATION,
                    skip_invalid_json=True,
                    exclude=exclude,
                )
            )
            if pretrain_on:
                runs = runs[
                    runs.platform.map(
                        lambda name: any(part.lower() in name.lower() for part in pretrain_on)
                    )
                ]
            if runs.empty:
                raise ValueError(
                    "no WarpX pretraining runs left after filtering "
                    f"(pretrain_on={pretrain_on or 'all'}, exclude={exclude or 'none'})"
                )
            runs = exclude_samples(runs, args.exclude_percent, args.exclude_seed)
            model = fit_pretrained(
                args.transfer,
                model_cls,
                runs,
                live_warpx.APPLICATION,
                platform="",
            )
            history_summary = (
                f"{len(runs)} WarpX builds across {runs['platform'].nunique()} platforms"
            )

        pretrained_file = "pretrained.joblib"
        joblib.dump(model, args.output / pretrained_file)

    if pretrained_file is None:
        # Normal (cold-start) active sampling, as in sample.py: no transfer regime and no
        # training applications, so sessions count as approach 1 ("platform") in the evaluation.
        transfer = None
        pretrain_apps = []
        pretrain_on = []
    else:
        transfer = args.transfer
        if not pretrain_apps and args.transfer in CROSS_APPLICATION_TRANSFERS:
            pretrain_apps = other_apps
        elif args.transfer not in CROSS_APPLICATION_TRANSFERS:
            pretrain_apps = []

    config = {
        "application": live_warpx.APPLICATION,
        "model": args.model,
        "pretrained": args.pretrained,
        "transfer": transfer,
        "pretrained_file": pretrained_file,
        "space_file": "space.json",
        "exclude": exclude,
        **({"exclude_percent": args.exclude_percent, "exclude_seed": args.exclude_seed}
           if args.exclude_percent and pretrained_file else {}),
        "pretrain_apps": pretrain_apps,
        "pretrain_on": pretrain_on,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        f"Prepared WarpX sampler: model={args.model}, pretrained={args.pretrained}, "
        f"transfer={transfer or 'none (cold start)'}, arch={args.arch or 'all'}, "
        f"exclude={exclude or 'none'}"
        + (f", exclude_percent={args.exclude_percent} (seed={args.exclude_seed})" if args.exclude_percent else "")
        + f", history={history_summary}"
    )


def run(argv):
    cfg = json.loads((SAMPLER_DIR / "config.json").read_text())
    has_pretrained = bool(cfg.get("pretrained_file"))
    gpu_flag = "--gpus all " if DEVICE == "cuda" else ""
    extra_lines = []
    if has_pretrained and cfg.get("transfer"):
        extra_lines.append(f"  transfer:   {cfg['transfer']}")
    if has_pretrained and cfg.get("pretrain_apps"):
        extra_lines.append(f"  train apps: {', '.join(cfg['pretrain_apps'])}")
    if has_pretrained and cfg.get("pretrain_on"):
        extra_lines.append(f"  train on:   {', '.join(cfg['pretrain_on'])}")
    if cfg.get("exclude"):
        extra_lines.append(f"  exclude:    {cfg['exclude']}")
    if has_pretrained and cfg.get("exclude_percent"):
        extra_lines.append(f"  pretrain exclude: {cfg['exclude_percent']}% (seed {cfg['exclude_seed']})")
    extra_block = ("\n".join(extra_lines) + "\n") if extra_lines else ""
    pretrained_line = (
        f"  pretrained: {cfg['pretrained']} (disable with --no-pretrained)\n"
        if has_pretrained
        else "  pretrained: none (normal cold-start active sampling, no transfer learning)\n"
    )

    parser = argparse.ArgumentParser(
        prog="sample",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            f"Active sampling{' & transfer-learning' if has_pretrained else ''} container for WarpX\n"
            f"  device:     {DEVICE}\n"
            f"  model:      {cfg['model']} (default from config.json; override with --model)\n"
            f"{pretrained_line}"
            f"{extra_block}\n"
            f"Usage:\n"
            f"  docker run --rm {gpu_flag}-v ./out:/data <image> [options]"
        ),
    )
    parser.add_argument(
        "--model",
        choices=MODEL_TYPES,
        default=cfg["model"],
        help=f"Local active-sampling model (default: {cfg['model']})",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Ignore the baked-in pretrained model and run cold-start active sampling",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Number of builds to benchmark (2-25, default: {DEFAULT_STEPS})",
    )
    parser.add_argument(
        "--initial",
        type=int,
        default=DEFAULT_INITIAL,
        help=f"Startup builds before the local model takes over (default: {DEFAULT_INITIAL})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEARCH_SEED,
        help=f"Random seed (default: {SEARCH_SEED})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Parallel compile jobs for WarpX (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"OpenMP threads for WarpX CPU benchmarks (default: {DEFAULT_THREADS})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Directory for session results (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)

    if args.workers <= 0 or args.threads <= 0:
        parser.error("--workers and --threads must be positive")

    use_pretrained = not args.no_pretrained and has_pretrained
    if args.model == "random" and use_pretrained:
        parser.error(
            "random sampling cannot correct a historical model (pass --no-pretrained for cold-start random)"
        )

    if DEVICE == "cuda":
        if (
            not shutil.which("nvidia-smi")
            or subprocess.run(
                ["nvidia-smi", "-L"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            != 0
        ):
            sys.exit("error: no NVIDIA GPU detected in container; run with --gpus all")

    WORKDIR.mkdir(parents=True, exist_ok=True)

    values = json.loads((SAMPLER_DIR / cfg["space_file"]).read_text())
    pretrained = (
        BaseModel.load(SAMPLER_DIR / cfg["pretrained_file"]) if use_pretrained else None
    )
    model_type = None if args.model == "random" else seeded(args.model, args.seed)
    pretrained_name = cfg["pretrained"] if use_pretrained else "none"
    # Transfer settings only describe a pretrained model. Without one (pretrained "none" image or
    # --no-pretrained) the session is normal active sampling like sample.py: no "transfer" key, so
    # the evaluation treats it as a cold start of approach 1 ("platform", fixed application).
    transfer_settings = {}
    if use_pretrained:
        transfer_settings["transfer"] = cfg.get("transfer") or NOTHING_FIXED
        if cfg.get("pretrain_apps"):
            transfer_settings["pretrain_apps"] = cfg["pretrain_apps"]
        if cfg.get("pretrain_on"):
            transfer_settings["pretrain_on"] = cfg["pretrain_on"]

    reset_warning_log()
    run_session(
        live_warpx,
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
            "pretrained": pretrained_name,
            **transfer_settings,
            **({"exclude": cfg["exclude"]} if cfg.get("exclude") else {}),
            **({"exclude_percent": cfg["exclude_percent"], "exclude_seed": cfg["exclude_seed"]}
               if cfg.get("exclude_percent") else {}),
            "steps": args.steps,
            "initial": args.initial,
            "seed": args.seed,
            "workers": args.workers,
            "threads": args.threads,
            "device": DEVICE,
        },
        options={
            "source": str(WARPX_SRC),
            "workers": args.workers,
            "threads": args.threads,
        },
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        prepare(sys.argv[2:])
    else:
        run(sys.argv[1:])
