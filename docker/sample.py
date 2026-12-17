#!/usr/bin/env python3
"""Active-sampling entry point of the Docker images and the student-cluster jobs.

One script for every application with a live backend (ml/live_<app>.py):
    ACTIVE_SAMPLING_APP=llama.cpp (default), milc or gromacs, or `sample prepare --app <app>`.

    sample prepare --app APP ...   train the pretrained model and write the flag space (image build / cluster setup)
    sample [options]               run one live session on this machine with the prepared sampler
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

for candidate in (Path(__file__).resolve().parent.parent, Path("/workspace")):
    if (candidate / "ml").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from ml import live_gromacs, live_llama, live_milc
from ml.active_sampling import DEFAULT_INITIAL, seeded
from ml.live import run_session
from ml.load import REPOSITORY_ROOT, app_options, load_table, sampling_values
from ml.models import MODEL_TYPES
from ml.models.common import BaseModel
from ml.models.gaussian_process import reset_warning_log
from ml.search import SEARCH_SEED
from ml.system import discover

# Applications with a live backend: name -> (module, folder in the repository)
LIVE_APPS = {live_llama.APPLICATION: (live_llama, "llama"), live_milc.APPLICATION: (live_milc, "milc"),
             live_gromacs.APPLICATION: (live_gromacs, "gromacs")}
APP = os.environ.get("ACTIVE_SAMPLING_APP", live_llama.APPLICATION)
SAMPLER_DIR = Path(os.environ.get("SAMPLER_DIR", "/opt/sampler"))
LLAMA_SOURCE = Path(os.environ.get("LLAMA_SOURCE", "/opt/llama.cpp"))
GGUF_DIR = Path(os.environ.get("LLAMA_GGUF_DIR", "/opt/gguf"))
WORKDIR = Path(os.environ.get("WORKDIR", "/var/tmp/dphpc-work"))
DEVICE = os.environ.get("ACTIVE_SAMPLING_DEVICE", "cpu")
DEFAULT_STEPS = int(os.environ.get("ACTIVE_SAMPLING_STEPS", "25"))
DEFAULT_OUTPUT = os.environ.get("OUTPUT_DIR", "/data")
# Per-application rules for live sessions only (never applied to the training data): <app>/active-sampling-space.json
SPACE_POLICY = "active-sampling-space.json"


def usable_cpus():
    """Logical CPUs this process may use (nproc), not the whole machine."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def physical_cores():
    """Physical cores among the usable CPUs: the OpenMP thread count of MILC and GROMACS, the same rule as the
    measurement campaigns (milc/student-cluster/campaign_node.sbatch, gromacs/student-cluster/
    campaign_gromacs_node.sbatch: 4 on a 2080 Ti job, 3 on a 5060 Ti job, 8 on a Ryzen 7 5800X; 10 on GB10,
    whose lscpu numbers the cores of its two clusters alike, so the GROMACS GB10 job sets GROMACS_THREADS).
    Falls back to the CPU count without lscpu."""
    try:
        text = subprocess.check_output(["lscpu", "-p=CPU,CORE"], text=True)
        core = dict(line.split(",") for line in text.splitlines() if not line.startswith("#"))
        return len({core[str(cpu)] for cpu in os.sched_getaffinity(0)}) or usable_cpus()
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, AttributeError):
        return usable_cpus()


def apply_policy(space, policy, device):
    """Remove values from the session's flag space (e.g. builds known to fail or to take hours).
    policy: {"<device>": {"remove": {option: [values]}, "pin": {option: value}}}"""
    rules = policy.get(device, {})
    for option, values in rules.get("remove", {}).items():
        if option in space:
            space[option] = [choice for choice in space[option] if choice not in values]
            if not space[option]:
                raise ValueError(f"{SPACE_POLICY} removes every value of {option}")
    for option, setting in rules.get("pin", {}).items():
        if option in space:
            space[option] = [setting]
    return space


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


def prepare(argv):
    parser = argparse.ArgumentParser(description="Generate pretrained weights and flag space for the image.")
    parser.add_argument("--app", choices=sorted(LIVE_APPS), default=APP,
                        help=f"Application (default: $ACTIVE_SAMPLING_APP or {live_llama.APPLICATION})")
    parser.add_argument("--model", choices=MODEL_TYPES, required=True)
    parser.add_argument("--pretrained", choices=["none"] + [n for n in MODEL_TYPES if n != "random"], required=True)
    parser.add_argument("--arch", help="Target CPU architecture (e.g. amd64, arm64)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=DEVICE,
                        help="Backend of the sessions; selects the rules of <app>/active-sampling-space.json "
                             "(default: $ACTIVE_SAMPLING_DEVICE or cpu)")
    parser.add_argument("--seed", type=int, default=SEARCH_SEED)
    parser.add_argument("--exclude", metavar="REGEX",
                        help="Exclude runs whose path, platform, or GPU matches REGEX (case-insensitive)")
    parser.add_argument("--exclude-percent", type=float, default=0.0, metavar="PCT",
                        help="Randomly exclude PCT%% of pretraining samples independently per sample (0-100, default: 0)")
    parser.add_argument("--exclude-seed", type=int, default=0,
                        help="Random seed for --exclude-percent (default: 0)")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.model == "random" and args.pretrained != "none":
        parser.error("random sampling cannot correct a historical model")
    if not (0.0 <= args.exclude_percent < 100.0):
        parser.error("--exclude-percent must be in [0, 100)")
    exclude = args.exclude or None
    if exclude is not None:
        try:
            re.compile(exclude, re.IGNORECASE)
        except re.error as error:
            parser.error(f"invalid --exclude regex: {error}")

    reset_warning_log()
    module, folder = LIVE_APPS[args.app]
    runs = app_options(load_table(args.data, module.APPLICATION, skip_invalid_json=True, exclude=exclude))
    args.output.mkdir(parents=True, exist_ok=True)

    space = sampling_values(runs, {"cpu_arch": args.arch} if args.arch else None)
    policy_file = REPOSITORY_ROOT / folder / SPACE_POLICY
    policy = json.loads(policy_file.read_text()) if policy_file.is_file() else {}
    space = apply_policy(space, policy, args.device)
    (args.output / "space.json").write_text(json.dumps(space, indent=2, sort_keys=True) + "\n")

    train_runs = runs
    pretrained_file = None
    if args.pretrained != "none":
        train_runs = exclude_samples(runs, args.exclude_percent, args.exclude_seed)
        model = seeded(args.pretrained, args.seed)().fit(train_runs)
        pretrained_file = "pretrained.joblib"
        model.save(args.output / pretrained_file)

    config = {
        "application": module.APPLICATION,
        "model": args.model,
        "pretrained": args.pretrained,
        "pretrained_file": pretrained_file,
        "space_file": "space.json",
        "exclude": exclude,
        **({"exclude_percent": args.exclude_percent, "exclude_seed": args.exclude_seed}
           if args.exclude_percent else {}),
    }
    if policy.get(args.device):
        config["space_policy"] = {"device": args.device, **policy[args.device]}
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    exclude_random_summary = (
        f", exclude_percent={args.exclude_percent} (seed={args.exclude_seed}, kept {len(train_runs)}/{len(runs)})"
        if args.exclude_percent else ""
    )
    print(f"Prepared {module.APPLICATION} sampler: model={args.model}, pretrained={args.pretrained}, "
          f"arch={args.arch or 'all'}, exclude={exclude or 'none'}{exclude_random_summary}, "
          f"{len(runs)} builds across {runs['platform'].nunique()} platforms")


def live_options(application):
    """Settings for ml/live_<app>.py prepare(): sources and parallelism of this machine or job."""
    if application == live_gromacs.APPLICATION:
        # Source tree, FFTW tarball and the benchmark inputs (water_0048.tpr for CPU, water_0096.tpr for CUDA)
        # come from GROMACS_SRC, GROMACS_FFTW, GROMACS_INPUTS; CCCL (CUDA only) from CCCL_DIR (live_gromacs.prepare).
        options = {"workers": int(os.environ.get("GROMACS_WORKERS") or usable_cpus()),
                   "threads": int(os.environ.get("GROMACS_THREADS") or physical_cores())}
        for key, variable in (("source", "GROMACS_SRC"), ("fftw", "GROMACS_FFTW")):
            if os.environ.get(variable):
                options[key] = os.environ[variable]
        if os.environ.get("GROMACS_INPUTS"):
            options["tpr"] = str(Path(os.environ["GROMACS_INPUTS"]) / live_gromacs.BENCHMARKS[DEVICE][0])
        return options
    if application == live_milc.APPLICATION:
        # Sources, lattices and toolchain come from MILC_SRC, QUDA_SRC, MILC_DATA, LLVM_BIN (see live_milc.prepare).
        return {"workers": int(os.environ.get("MILC_WORKERS") or usable_cpus()),
                "threads": int(os.environ.get("MILC_THREADS") or physical_cores())}
    return {"source": str(LLAMA_SOURCE)}


def run(argv):
    cfg = json.loads((SAMPLER_DIR / "config.json").read_text())
    application = cfg.get("application", live_llama.APPLICATION)   # older samplers: llama.cpp only
    if application != APP:
        sys.exit(f"error: sampler in {SAMPLER_DIR} was prepared for {application}, "
                 f"but ACTIVE_SAMPLING_APP is {APP}")
    module, _ = LIVE_APPS[application]
    gpu_flag = "--gpus all " if DEVICE == "cuda" else ""
    exclude_line = f"  exclude:    {cfg['exclude']}\n" if cfg.get("exclude") else ""
    exclude_random_line = (
        f"  pretrain exclude: {cfg['exclude_percent']}% (seed {cfg['exclude_seed']})\n"
        if cfg.get("exclude_percent") else ""
    )
    parser = argparse.ArgumentParser(
        prog="sample",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            f"Active sampling container for {application}\n"
            f"  device:     {DEVICE}\n"
            f"  model:      {cfg['model']} (default from config.json; override with --model)\n"
            f"  pretrained: {cfg['pretrained']}\n"
            f"{exclude_line}{exclude_random_line}\n"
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
    if application == live_llama.APPLICATION:
        gguf_link = WORKDIR / "gguf"
        if not gguf_link.exists():
            gguf_link.symlink_to(GGUF_DIR)

    values = json.loads((SAMPLER_DIR / cfg["space_file"]).read_text())
    pretrained = BaseModel.load(SAMPLER_DIR / cfg["pretrained_file"]) if cfg["pretrained_file"] else None
    model_type = None if args.model == "random" else seeded(args.model, args.seed)   # as ml.main active-sampling

    options = live_options(application)
    print(f"{application} live options: {options}", flush=True)
    reset_warning_log()
    run_session(
        module,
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
            **({"exclude_percent": cfg["exclude_percent"], "exclude_seed": cfg["exclude_seed"]}
               if cfg.get("exclude_percent") else {}),
            "steps": args.steps,
            "initial": args.initial,
            "seed": args.seed,
            "device": DEVICE,
        },
        options=options,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        prepare(sys.argv[2:])
    else:
        run(sys.argv[1:])
