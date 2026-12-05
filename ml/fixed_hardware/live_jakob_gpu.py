"""Prepare and run the fixed-hardware sampler for Jakob's GTX 1660 Ti."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from ..active_sampling import DEFAULT_INITIAL, seeded
from ..evaluation_trace import validate_budget
from ..live import run_session, write_json
from ..load import HW, hardware_features, load_table, platform_name, sampling_values
from ..main import LIVE, LIVE_OPTIONS
from ..models import MODEL_TYPES
from ..models.gaussian_process import reset_warning_log
from ..search import SEARCH_SEED
from ..system import discover
from ..transfer import describe_history, fit_pretrained, pretraining_history, training_data


CPU = "AMD Ryzen Threadripper 1950X 16-Core Processor"
GPU = "NVIDIA GeForce GTX 1660 Ti"
PLATFORM = f"{CPU} + {GPU}"
HISTORY_PLATFORMS = (PLATFORM, f"{CPU} + CUDA device")
COMPUTE_CAPABILITY = 7.5
DEVICE, TRANSFER = "cuda", "application"
PRETRAINED_MODELS = ["none", *(name for name in MODEL_TYPES if name != "random")]


def prepare(args):
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"the sampler output {output} already exists. Please choose a fresh directory")
    if args.model == "random" and args.pretrained != "none":
        raise ValueError("random sampling requires --pretrained none")
    if args.pretrain_apps and args.app in args.pretrain_apps:
        raise ValueError("--pretrain-apps must exclude the target application")

    if args.space:
        space = json.loads(args.space.read_text())
        if not isinstance(space, dict) or not space or any(
            not isinstance(values, list) or not values or not all(isinstance(value, str) for value in values)
            for values in space.values()
        ):
            raise ValueError("--space must map flag names to nonempty lists of string values")
    else:
        app = LIVE[args.app]
        workload = app.workload_for_device(DEVICE) if hasattr(app, "workload_for_device") else None
        target = load_table(args.data, args.app, skip_invalid_json=True, workload=workload)
        space = sampling_values(target, {"cpu_arch": "x86_64"})

    prior = None
    if args.pretrained != "none":
        history = training_data(args.pretrain_data, args.app, applications=args.pretrain_apps)
        same_gpu = history.platform.isin(HISTORY_PLATFORMS) & (
            history[HW + "gpu_compute_capability"] == COMPUTE_CAPABILITY
        )
        # The historical and discovered labels refer to the same GPU. Normalize
        # across both labels when the transfer model scales each application's scores.
        history = history.loc[same_gpu].assign(platform=PLATFORM)
        history = pretraining_history(TRANSFER, None, history, args.app, PLATFORM)
        if history.empty:
            raise ValueError(f"found no other application measured on {PLATFORM}. Check --pretrain-data and --pretrain-apps")
        reset_warning_log()
        prior = fit_pretrained(TRANSFER, seeded(args.pretrained, args.seed), history, args.app, PLATFORM,
                               properties=args.app_properties)
        print(f"Pretrained {args.pretrained} on {len(history)} builds from {describe_history(prior)}", flush=True)

    config = {
        "application": args.app, "platform": PLATFORM, "device": DEVICE, "transfer": TRANSFER,
        "model": args.model, "pretrained": args.pretrained, "pretrain_seed": args.seed,
        "trained_on": prior.trained_on if prior is not None else [],
        "pretrained_file": "pretrained.joblib" if prior is not None else None,
        "space_file": "space.json",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staged = Path(temporary)
        write_json(staged / config["space_file"], space)
        if prior is not None:
            joblib.dump(prior, staged / config["pretrained_file"])
        write_json(staged / "config.json", config)
        staged.rename(output)
    print(f"Prepared {args.app} sampler in {output}")


def run(args):
    validate_budget(args.steps, args.initial)
    directory = args.sampler.expanduser().resolve()
    config = json.loads((directory / "config.json").read_text())
    if (config.get("transfer"), config.get("platform"), config.get("device")) != (TRANSFER, PLATFORM, DEVICE):
        raise ValueError("expected a sampler prepared by this fixed-hardware setup")

    application = config["application"]
    app = LIVE[application]
    supported = ("source", *LIVE_OPTIONS.get(application, ()))
    options = {}
    for name in ("source", "fftw", "tpr", "cccl", "threads", "workers"):
        value = getattr(args, name)
        if value is None:
            continue
        if name not in supported:
            raise ValueError(f"--{name} is unavailable for {application}")
        if isinstance(value, int) and value <= 0:
            raise ValueError(f"--{name} must be positive")
        options[name] = value

    system = discover()
    actual = platform_name(system)
    if actual != PLATFORM or hardware_features(system)["gpu_compute_capability"] != COMPUTE_CAPABILITY:
        raise ValueError(f"expected {PLATFORM} as the visible system and found {actual}. Check GPU access with nvidia-smi")

    space = json.loads((directory / config["space_file"]).read_text())
    prior = joblib.load(directory / config["pretrained_file"]) if config["pretrained_file"] else None
    model_type = None if config["model"] == "random" else MODEL_TYPES[config["model"]]
    work = args.workdir.expanduser().resolve()
    output = args.output or work / "fixed-hardware" / app.RESULTS
    reset_warning_log()
    return run_session(
        app, model_type, system, table=None, pretrain=lambda _platform: prior,
        steps=args.steps, initial=args.initial, seed=args.seed, device=DEVICE, workdir=work,
        output=output, values=space, options=options,
        settings={**config, **options, "sampler": str(directory), "steps": args.steps,
                  "initial": args.initial, "seed": args.seed},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("prepare", help="fit once and write the model and flag space")
    command.add_argument("--app", choices=sorted(LIVE), required=True, help="application to tune live")
    command.add_argument("--model", choices=MODEL_TYPES, default="gaussian-process", help="local model")
    command.add_argument("--pretrained", choices=PRETRAINED_MODELS, default="hardware", help="historical model")
    command.add_argument("--seed", type=int, default=SEARCH_SEED, help="historical fit seed")
    space = command.add_mutually_exclusive_group()
    space.add_argument("--data", nargs="+", help="target result folders/ZIPs for flag values (default: repo results)")
    space.add_argument("--space", type=Path, help="flag-space JSON for an application without benchmark results")
    command.add_argument("--pretrain-data", nargs="+", help="other apps' result folders/ZIPs (default: repo results)")
    command.add_argument("--pretrain-apps", nargs="+", choices=sorted(LIVE), help="restrict training applications")
    command.add_argument("--app-properties", help="override the default application properties folder")
    command.add_argument("--output", type=Path, required=True, help="where to write the sampler artifacts")
    command.set_defaults(func=prepare)

    command = commands.add_parser("run", help="build, benchmark and refit on Jakob's GPU")
    command.add_argument("--sampler", type=Path, required=True, help="directory written by prepare")
    command.add_argument("--workdir", type=Path, required=True, help="work folder with the benchmark sources and data")
    command.add_argument("--output", type=Path, help="session parent (default: <workdir>/fixed-hardware/<app>)")
    command.add_argument("--steps", type=int, default=25, help="sampling-attempt budget (default: 25)")
    command.add_argument("--initial", type=int, default=DEFAULT_INITIAL, help="successful startup builds (default: 2)")
    command.add_argument("--seed", type=int, default=SEARCH_SEED, help="seed for candidate search")
    command.add_argument("--source", help="target application source tree")
    command.add_argument("--threads", type=int, help="benchmark threads for GROMACS, MILC or WarpX")
    command.add_argument("--workers", type=int, help="build jobs for MILC or WarpX")
    for name in ("fftw", "tpr", "cccl"):
        command.add_argument(f"--{name}", help="override the corresponding GROMACS path in the work folder")
    command.set_defaults(func=run)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
