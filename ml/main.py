"""
Command line interface. Run from the repository root.

  train     read runs, train one model per application, save to models/<application>.joblib
  predict   build configuration for a machine, given its system.json
  suggest   configurations worth benchmarking next on a machine
  evaluate  one live active-sampling session with per-round evaluation (--mode live),
            or leave-one-platform-out model comparison (--mode platform)
  active-sampling  build and benchmark an application on this machine, refit, repeat

Data defaults to each application's local results folder. --data overrides it
with local folders or ZIP files.
--app optionally selects one application.

Examples:
  python -m ml.main train
  python -m ml.main predict --system system.json
  python -m ml.main suggest --system system.json
  python -m ml.main active-sampling --steps 10 --pretrained hardware
  python -m ml.main active-sampling --app gromacs --steps 10 --pretrained hardware

"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

from .active_sampling import DEFAULT_INITIAL, seeded
from .evaluate import leave_one_platform_out
from .evaluation_trace import validate_budget
from .load_gromacs import APPLICATION as GROMACS
from .load_llama import APPLICATION as LLAMA
from .load_milc import APPLICATION as MILC
from .load_warpx import APPLICATION as WARPX
from .load import APPS, HW, app_options, columns, describe, hardware_features, load_table, platform_name, strip
# Single model registry for CLI and evaluation
from .models import MODEL_TYPES, RandomBaseline
from .models.common import BaseModel, configs
from .models.gaussian_process import reset_warning_log
from . import live_gromacs, live_llama, live_milc, live_warpx
from .live import run_session
from .search import SEARCH_SEED, SEARCH_STARTS
from .system import as_measured, default_device, discover
from .transfer import (ABSTRACT_FLAGS_VARIABLE, CROSS_APPLICATION_TRANSFERS, DEFAULT_TRANSFER, NOTHING_FIXED, TRANSFERS,
                       describe_history, fit_pretrained, pretraining_history, training_data)
from .validation import flag_catalog


# Live build and benchmark module per application.
LIVE = {LLAMA: live_llama, GROMACS: live_gromacs, MILC: live_milc, WARPX: live_warpx}
LIVE_OPTIONS = {GROMACS: ("fftw", "tpr", "threads", "cccl"),
                MILC: ("threads", "workers"), WARPX: ("threads", "workers")}


def model_path(models, app, kind="hardware"):
    suffix = "" if kind == "hardware" else f".{kind}"
    return Path(models) / f"{app}{suffix}.joblib"


# Hardware features of the machine described by a system.json
def read_hardware(path):
    system = json.loads(Path(path).read_text())
    return platform_name(system), hardware_features(system)


def train(args):
    table = load_table(args.data, args.app, prompt=args.prompt, generate=args.generate, exclude=args.exclude)
    Path(args.models).mkdir(parents=True, exist_ok=True) # create a models folder
    
    for app, runs in table.groupby("application"): # for each application (e.g. llama)
        # removes build options that don't belong to the application being trained
        runs = app_options(runs)
        
        # train the model
        model = MODEL_TYPES[args.model]().fit(runs)
        if not isinstance(model, RandomBaseline):
            # Best measured builds per platform
            model.measured_winners = {
                platform: [{option: config[option] for option in model.options}
                           for config in configs(machine.nlargest(SEARCH_STARTS, "performance"))]
                for platform, machine in runs.groupby("platform")
            }
        model.save(model_path(args.models, app, args.model))

        # print summary
        print(f"== {app}: {runs['runs'].sum()} runs of {len(runs)} distinct builds "
              f"on {runs['platform'].nunique()} platform(s) "
              f"-> {model_path(args.models, app, args.model)}")
        if isinstance(model, RandomBaseline):
            print("random baseline: recorded option values; no performance model fitted\n")
            continue
        if hasattr(model, "uncertainty_method"):
            # Training fit quality and model-specific uncertainty method (no ridge noise estimate)
            print(f"training log-space R²: {model.r2:.3f}; "
                  f"uncertainty: {model.uncertainty_method}")
        else:
            # what the model learned
            print(f"model fit on the training data: explains {model.r2:.0%} of the measured performance differences, "
                  f"estimated noise ±{model.noise:.1%}")
        print("\nper machine and option: the value the model picks, then what each other value costs")
        for platform, machine in runs.groupby("platform"):
            hardware = {strip(c): machine[c].iloc[0] for c in columns(machine, HW)}
            decisions = model.decisions(hardware)
            print(f"\n  {platform}  ({len(machine)} builds measured)")
            if decisions.empty:
                print("    no alternative option values available")
                continue
            # options with the most expensive wrong choice first
            order = decisions.groupby("option")["cost"].min().sort_values().index
            # columns as wide as the longest option name and value (compiler flags are long)
            width = decisions["option"].str.len().max()
            value_width = max(decisions["value"].astype(str).str.len().max(),
                              decisions["alternative"].astype(str).str.len().max())
            for option in order:
                rows = decisions[decisions["option"] == option].sort_values("cost", ascending=False)
                print(f"    {option:{width}s}  {rows['value'].iloc[0]}")
                for _, d in rows.iterrows():
                    also = "".join(f"  (with {o}={v})" for o, v in d["also"].items())
                    print(f"    {'':{width}s}  {d['alternative']:{value_width}s}  "
                          f"{d['cost']:+5.0%} ±{d['uncertainty']:.0%}{also}")
        print()


def predict(args):
    platform, hardware = read_hardware(args.system)
    values = json.loads(Path(args.space).read_text()) if args.space else None
    # One selected application or all saved models
    apps = [args.app] if args.app else [app for app in APPS if model_path(args.models, app, args.model).is_file()]
    if not apps:
        raise ValueError("no trained models found; run python -m ml.main train first")
    for app in apps:
        flag_catalog(app)
        model = BaseModel.load(model_path(args.models, app, args.model))
        if isinstance(model, RandomBaseline):
            # A fresh generator avoids replaying the state saved during training.
            model.rng = np.random.default_rng(args.seed)
            config, predicted = model.predict(hardware, search=args.search)
        else:
            winners = getattr(model, "measured_winners", {})
            anchors = winners.get(platform, []) + [
                build for source, builds in winners.items() if source != platform for build in builds]
            config, predicted = model.predict(hardware, search=args.search, seed=args.seed,
                                              values=values, anchors=anchors)
        print(f"== {app}")
        for argument in describe(app, config).split(" "):
            print(argument)
        if predicted is not None:
            print(f"# predicted performance: {predicted:.3f} of the best build on this machine")


def suggest(args):
    table = load_table(args.data, args.app, prompt=args.prompt, generate=args.generate, exclude=args.exclude)
    platform, hardware = read_hardware(args.system)
    values = json.loads(Path(args.space).read_text()) if args.space else None
    # Fresh model and measured builds per application
    for app, runs in table.groupby("application"):
        runs = app_options(runs)
        model = MODEL_TYPES[args.model]().fit(runs)
        measured = configs(runs[runs["platform"] == platform])
        suggestions = model.suggest(hardware, measured, n=args.n, search=args.search,
                                    seed=args.seed, values=values)
        print(f"== {app}")
        if not suggestions:
            print("search found no valid unmeasured configurations")
        for config, mean, spread in suggestions:
            print(f"predicted {mean:.3f} ± {spread:.3f}:  {describe(app, config)}")


def evaluate(args):
    if args.mode == "live":
        if not args.model or len(args.model) != 1 or not args.pretrained or len(args.pretrained) != 1:
            raise ValueError("live evaluation requires one --model and one --pretrained (use none for no pretraining)")
        args.model, args.pretrained = args.model[0], args.pretrained[0]
        if args.model == "random" and args.pretrained != "none":
            raise ValueError("random sampling cannot correct a historical model")
        return active_sampling(args, evaluation=True)
    table = load_table(args.data, args.app, prompt=args.prompt, generate=args.generate, exclude=args.exclude)
    # Separate validation per application
    for app, runs in table.groupby("application"):
        runs = app_options(runs)
        print(f"== {app}: leave one platform out")
        if runs["platform"].nunique() < 2:
            print("needs runs from at least 2 platforms; found only:", *runs["platform"].unique())
            continue
        result = leave_one_platform_out(runs, random_trials=args.random_trials, seed=args.seed)
        print(result.round(3).to_string(index=False))
        scores = ["error", "model", "error_interactions", "interactions", "baseline",
                  "error_three_way", "three_way", "no_hardware", "no_hardware_interactions",
                  "random"]
        # Automatic inclusion of new model scores/errors in averages
        # Exclusion of labels, counts and random spread
        scores += [c for c in result if c not in scores + ["platform", "runs", "random_std"]]
        print("\naverage:", result[scores].mean().round(3).to_dict())


# Fit on the history selected by --transfer, or return None without --pretrained.
def pretrain(table, app, platform, args, history=None):
    if not args.pretrained or args.pretrained == "none":
        return None
    transfer = getattr(args, "transfer", DEFAULT_TRANSFER)
    others = checked_history(transfer, table, history, app, platform, args)
    model = fit_pretrained(transfer, MODEL_TYPES[args.pretrained], others, app, platform,
                           getattr(args, "app_properties", None))
    if transfer in CROSS_APPLICATION_TRANSFERS:
        print(f"pretrained {args.pretrained} on {describe_history(model)}")
    else:
        print(f"pretrained {args.pretrained} on:", *others["platform"].unique())
    return model


def checked_history(transfer, table, history, app, platform, args):
    """pretraining_history, or a ValueError that says why it is empty."""
    others = pretraining_history(transfer, table, history, app, platform, pretrain_on=args.pretrain_on)
    if others.empty:
        if transfer in CROSS_APPLICATION_TRANSFERS:
            raise ValueError(no_application_history(history, app, platform, args))
        raise ValueError("requested historical model has no other platforms after workload filtering")
    return others


def no_application_history(history, app, platform, args):
    if args.transfer == NOTHING_FIXED:
        matching = f" matching {' '.join(args.pretrain_on)}" if args.pretrain_on else ""
        return (f"{app} / {platform}: no runs from other applications on other platforms{matching}; "
                "check --pretrain-data, --pretrain-apps and --pretrain-on")
    where = (f"platforms matching {' '.join(args.pretrain_on)}" if args.pretrain_on
             else f"platform {platform!r}")
    measured = sorted(history.platform.unique()) if history is not None else []
    return (f"application transfer to {app}: no other application measured on {where}; "
            f"platforms with other applications: {measured} (choose them with --pretrain-on)")


# The sampling loop is shared. Each live module supplies its own build and benchmark.
def active_sampling(args, *, evaluation=False):
    app = args.app or LLAMA
    backend = LIVE[app]
    system = json.loads(Path(args.system).read_text()) if args.system else discover()
    options = {name: getattr(args, name) for name in ("source", *LIVE_OPTIONS.get(app, ()))
               if getattr(args, name, None) is not None}
    device = args.device or default_device(system)
    system = as_measured(system, device)
    table = None
    use_history = args.pretrained not in (None, "none")
    # The table supplies the flag space and, for platform transfer, the pretrained model.
    if not args.space or (use_history and args.transfer == DEFAULT_TRANSFER):
        workload = backend.workload_for_device(device) if app == MILC else None
        table = load_table(args.data, app, skip_invalid_json=True,
                           prompt=args.prompt, generate=args.generate, exclude=args.exclude, workload=workload)
    history = None
    if use_history:
        if args.transfer in CROSS_APPLICATION_TRANSFERS:
            history = training_data(args.pretrain_data, app, applications=args.pretrain_apps,
                                    prompt=args.prompt, generate=args.generate)
        # Fail before the first build, not after the session started
        checked_history(args.transfer, table, history, app, platform_name(system), args)
    values = json.loads(Path(args.space).read_text()) if args.space else None
    if table is None and not isinstance(values, dict):
        raise ValueError("--space must contain a JSON mapping of flags to allowed values")
    # The local model is seeded like the session (random_state=seed; seed 0 = the default), as in the simulation
    run_session(backend, None if args.model == "random" else seeded(args.model, args.seed), system, table,
                pretrain=lambda platform: pretrain(table, app, platform, args, history),
                steps=args.steps, initial=args.initial, seed=args.seed, device=device,
                workdir=args.workdir, output=args.output, evaluation=evaluation,
                values=values,
                settings={name: value for name, value in vars(args).items() if name != "func"},
                options=options)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="models", help="folder with one saved model per application")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train")
    p.add_argument("--model", choices=MODEL_TYPES, default="hardware", help="model to train; baseline files are saved separately")
    p.add_argument("--data", nargs="+", help="local folders/ZIPs; defaults to application results folders")
    p.add_argument("--app", choices=sorted(APPS), help="train only this application; default: all discovered applications")
    p.set_defaults(func=train)

    p = sub.add_parser("predict")
    p.add_argument("--model", choices=MODEL_TYPES, default="hardware", help="saved model to use")
    p.add_argument("--seed", type=int, default=SEARCH_SEED, help="seed for random or bounded search")
    p.add_argument("--search", choices=["local", "bounded", "exhaustive"], default="bounded",
                   help="bounded: sample globally and refine the top builds (default); "
                        "local: fast search, exact for hardware/no-hardware; "
                        "exhaustive: predict every combination, slow")
    p.add_argument("--app", choices=sorted(APPS), help="default: all available trained applications")
    p.add_argument("--system", required=True, help="system.json of the target machine")
    p.add_argument("--space", help="JSON mapping flags to allowed values for --search bounded")
    p.set_defaults(func=predict)

    p = sub.add_parser("suggest")
    p.add_argument("--model", choices=[name for name in MODEL_TYPES if name != "random"],
                   default="hardware", help="model to train for suggestions")
    p.add_argument("--app", choices=sorted(APPS), help="default: all discovered applications")
    p.add_argument("--system", required=True, help="system.json of the target machine")
    p.add_argument("--data", nargs="+", help="local folders/ZIPs; defaults to application results folders")
    p.add_argument("-n", type=int, default=5, help="number of configurations to suggest")
    p.add_argument("--search", choices=["bounded", "preset"], default="bounded",
                   help="bounded: sample and refine (default); preset: scan all combinations of fitted flag values")
    p.add_argument("--seed", type=int, default=SEARCH_SEED, help="seed for bounded UCB search")
    p.add_argument("--space", help="JSON mapping flags to allowed values")
    p.set_defaults(func=suggest)

    p = sub.add_parser("evaluate", help="live session with per-round evaluation, or leave-one-platform-out comparison "
                                        "(replays on measured builds: active-sampling/simulate_approaches.py)")
    p.add_argument("--mode", choices=("live", "platform"), required=True)
    p.add_argument("--model", nargs="+", choices=MODEL_TYPES, help="live: the one local model")
    p.add_argument("--pretrained", "--historical", nargs="+", dest="pretrained",
                   choices=["none"] + [n for n in MODEL_TYPES if n != "random"],
                   help="live: the one pretrained model, or none (--historical is an old alias)")
    p.add_argument("--steps", type=int, default=25, help="sampling-attempt budget, at most 25; prediction checks are separate")
    p.add_argument("--initial", type=int, default=DEFAULT_INITIAL)
    p.add_argument("--output", default="evaluation-results", help="live: parent of the session directory")
    p.add_argument("--system", help="live target system.json; default: detect")
    p.add_argument("--device", choices=("cpu", "cuda"))
    p.add_argument("--workdir", default=os.environ.get("DATA_DIR", "/data"))
    p.add_argument("--space", help="live flag-space JSON")
    p.add_argument("--pretrain-on", nargs="+")
    p.add_argument("--random-trials", type=int, default=1000, help="random selections per held-out platform (default: 1000)")
    p.add_argument("--seed", type=int, default=0,
                   help="random evaluation seed; live: start builds, candidate search and the local model (default: 0)")
    p.add_argument("--app", choices=sorted(APPS), help="default: all discovered applications")
    p.add_argument("--data", nargs="+", help="local folders/ZIPs; defaults to application results folders")
    p.set_defaults(func=evaluate)

    p = sub.add_parser("active-sampling", help="live active sampling on this machine")
    p.add_argument("--app", choices=sorted(APPS), help="application to build and benchmark (default: llama.cpp)")
    p.add_argument("--steps", type=int, required=True, help="sampling attempts, including failures; prediction checks are separate")
    p.add_argument("--model", choices=MODEL_TYPES, default="gaussian-process",
                   help="local model refitted after every build (default: gaussian-process)")
    p.add_argument("--pretrained", choices=["none"] + [name for name in MODEL_TYPES if name != "random"],
                   help="transfer learning: this model, fitted on the other machines (--transfer application: "
                        "on the other applications of this machine), corrected by --model")
    p.add_argument("--pretrain-on", nargs="+",
                   help="pretrain only on platforms containing one of these words, e.g. Threadripper Cortex "
                        "(--transfer application: instead of this machine's exact name)")
    p.add_argument("--initial", type=int, default=DEFAULT_INITIAL,
                   help="start builds before the local model: random, or --pretrained top picks (default: 2, minimum 2)")
    p.add_argument("--seed", type=int, default=SEARCH_SEED,
                   help="seed for start builds, candidate search and the local model (random_state)")
    p.add_argument("--device", choices=("cpu", "cuda"), default=os.environ.get("ACTIVE_SAMPLING_DEVICE"),
                   help="benchmark backend (default: auto-detect)")
    p.add_argument("--system", help="system.json of this machine (default: detect now)")
    p.add_argument("--workdir", default=os.environ.get("DATA_DIR", "/data"),
                   help="work folder containing the application sources and build/ (default: $DATA_DIR or /data)")
    p.add_argument("--output", help="parent folder of the session (default: <workdir>/active-sampling/<app>; not the results folder of --data, so that a session does not become training data of the next one)")
    p.add_argument("--space", help="JSON mapping flags to allowed values; default: values in --data")
    p.add_argument("--data", nargs="+", help="local folders/ZIPs; defaults to application results folders")
    p.set_defaults(func=active_sampling)

    for command in ("train", "suggest", "evaluate", "active-sampling"):
        command_parser = sub.choices[command]
        command_parser.add_argument("--prompt", type=int, default=512,
                                    help="llama.cpp prompt tokens to select (default: 512)")
        command_parser.add_argument("--generate", type=int, default=128,
                                    help="llama.cpp generated tokens to select (default: 128)")
        command_parser.add_argument("--exclude", metavar="REGEX",
                                    help="exclude runs whose path, platform, or GPU matches REGEX (case-insensitive)")
    for command in ("active-sampling", "evaluate"):
        command_parser = sub.choices[command]
        group = command_parser.add_argument_group("transfer across applications (ml/transfer.py)")
        group.add_argument("--transfer", choices=TRANSFERS, default=DEFAULT_TRANSFER,
                           help="history of --pretrained: platform = the same application on the other machines "
                                "(default); application = other applications measured on this machine; "
                                "nothing-fixed = other applications on other machines")
        group.add_argument("--pretrain-data", nargs="+",
                           help="runs of the other applications for application or nothing-fixed transfer (folders/ZIPs); "
                                "default: their results folders")
        group.add_argument("--pretrain-apps", nargs="+", choices=sorted(APPS),
                           help="only these training applications (default: all but --app)")
        group.add_argument("--app-properties",
                           help="folder with one properties JSON per application "
                                "(default: properties/GPT_6.2_Medium)")
        group.add_argument("--abstract-flags", metavar="FOLDER",
                           help="folder of LLM abstract flag files, one per application (properties/abstract_flags/<model>); default: the generic rules of ml/concepts.py only")
        command_parser.add_argument("--source", help="live source tree (defaults: $LLAMA_CLANG_SRC for llama.cpp CUDA "
                                                    "if set, <workdir>/llama.cpp, or <workdir>/<app>/<app>-src; "
                                                    "MILC_SRC and WARPX_SRC also supported)")
        command_parser.add_argument("--threads", type=int,
                                    help="OpenMP benchmark threads for GROMACS, MILC or WarpX "
                                         "(default: all available cores for GROMACS, 8 otherwise)")
        command_parser.add_argument("--workers", type=int, help="parallel compile jobs for MILC or WarpX (default: 4)")
        group = command_parser.add_argument_group("GROMACS live sampling")
        group.add_argument("--fftw", help="FFTW tarball (default: <workdir>/gromacs/fftw-3.3.10.tar.gz)")
        group.add_argument("--tpr", help="benchmark input (defaults under <workdir>/gromacs/inputs/ "
                                         "are water_0048.tpr for CPU and water_0096.tpr for CUDA)")
        group.add_argument("--cccl", help="Clang CUDA CCCL headers (default: $CCCL_DIR or <workdir>/gromacs/cccl-3.4.3)")

    args = parser.parse_args()
    if getattr(args, "exclude", None):
        try:
            re.compile(args.exclude, re.IGNORECASE)
        except re.error as error:
            parser.error(f"invalid --exclude regex: {error}")
    if hasattr(args, "prompt"):
        if args.prompt <= 0 or args.generate <= 0:
            parser.error("--prompt and --generate must be positive")
        live = args.command == "active-sampling" or (args.command == "evaluate" and args.mode == "live")
        if live and (args.app or LLAMA) == LLAMA and (args.prompt, args.generate) != (512, 128):
            parser.error("live sampling uses pp512/tg128; require --prompt 512 --generate 128")
        if getattr(args, "source", None) is not None and not live:
            parser.error("--source requires live sampling")
        for name in sorted({name for options in LIVE_OPTIONS.values() for name in options}):
            setting = getattr(args, name, None)
            if setting is None:
                continue
            if not live or name not in LIVE_OPTIONS.get(args.app, ()):
                apps = ", ".join(app for app, options in LIVE_OPTIONS.items() if name in options)
                parser.error(f"--{name} requires live sampling with --app set to one of {apps}")
            if isinstance(setting, int) and setting <= 0:
                parser.error(f"--{name} must be positive")
    transfer = getattr(args, "transfer", DEFAULT_TRANSFER)
    if transfer not in CROSS_APPLICATION_TRANSFERS and any(
            getattr(args, name, None) for name in ("pretrain_data", "pretrain_apps", "app_properties", "abstract_flags")):
        parser.error("--pretrain-data, --pretrain-apps, --app-properties and --abstract-flags "
                     "require --transfer application or --transfer nothing-fixed")
    if getattr(args, "abstract_flags", None):
        if not Path(args.abstract_flags).is_dir():
            parser.error(f"--abstract-flags: no folder {args.abstract_flags}")
        os.environ[ABSTRACT_FLAGS_VARIABLE] = str(Path(args.abstract_flags).resolve())  # read by ml.transfer
    if transfer in CROSS_APPLICATION_TRANSFERS:
        if args.command == "evaluate" and args.mode == "platform":
            parser.error(f"--transfer {transfer} works with evaluate --mode live")
        if args.pretrain_apps and (args.app or LLAMA) in args.pretrain_apps:
            parser.error("--pretrain-apps must not contain the target application (--app)")
    if args.command == "predict" and args.space and (args.search != "bounded" or args.model == "random"):
        parser.error("predict --space requires --search bounded and a performance model")
    if args.command == "suggest" and args.space and args.search == "preset":
        parser.error("suggest --space requires --search bounded")
    if args.command == "active-sampling" or (args.command == "evaluate" and args.mode != "platform"):
        try:
            validate_budget(args.steps, args.initial)
        except ValueError as error:
            parser.error(str(error))
        if args.command == "active-sampling" and args.model == "random" and args.pretrained not in (None, "none"):
            parser.error("random sampling cannot correct a historical model")
    # Fresh GP warning log per run; fits (also parallel workers) then append
    reset_warning_log()
    args.func(args)


if __name__ == "__main__":
    main()
