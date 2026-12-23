#!/usr/bin/env python3
"""Train the pretrained active-sampling model (llama.cpp, MILC or GROMACS) locally with one hardware excluded
and package weights + flag space into a single .tar.gz archive or an unpacked directory."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_sample_module():
    sample_path = REPO_ROOT / "docker" / "sample.py"
    spec = importlib.util.spec_from_file_location("dphpc_docker_sample", sample_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {sample_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


docker_sample = _load_sample_module()
from ml.load import app_options, load_table  # noqa: E402
from ml.models import MODEL_TYPES  # noqa: E402
from ml.search import SEARCH_SEED  # noqa: E402

# Application -> folder in the repository (training data <folder>/results, archive <folder>-weights-*.tar.gz)
APP_FOLDERS = {name: folder for name, (_, folder) in docker_sample.LIVE_APPS.items()}

DEVICE_DEFAULTS = {
    "1080ti": {"arch": "amd64", "exclude": "1080ti"},
    "2080ti": {"arch": "amd64", "exclude": "2080ti"},
    "5060ti": {"arch": "amd64", "exclude": "5060ti"},
    "gb10": {"arch": "arm64", "exclude": "gb10"},
}


def sanitize_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return slug or "custom"


def installed_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scikit-learn", "joblib"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_exclude_suffix(percent: float, seed: int) -> str:
    if not percent:
        return ""
    pct_tag = f"{percent:.10f}".rstrip("0").rstrip(".")
    return f"-exclude-{pct_tag}-{seed}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--app",
        choices=sorted(APP_FOLDERS),
        default="llama.cpp",
        help="Application (default: llama.cpp).",
    )
    parser.add_argument(
        "--device",
        choices=sorted(DEVICE_DEFAULTS),
        help="Target cluster CUDA device; sets default --arch and --exclude if omitted.",
    )
    parser.add_argument(
        "--exclude",
        metavar="REGEX",
        help="Case-insensitive regex of runs/platforms/GPUs to exclude from training "
             "(required unless --device is provided).",
    )
    parser.add_argument(
        "--exclude-percent",
        type=float,
        default=0.0,
        metavar="PCT",
        help="Randomly exclude PCT%% of raw pretraining runs before aggregation/normalization (0-100, default: 0).",
    )
    parser.add_argument(
        "--exclude-seed",
        type=int,
        default=0,
        help="Random seed for --exclude-percent (default: 0).",
    )
    parser.add_argument(
        "--arch",
        choices=("amd64", "arm64"),
        help="Target CPU architecture for sampling_values (inferred from --device when omitted).",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_TYPES,
        default="gaussian-process",
        help="Local active-sampling model (default: gaussian-process).",
    )
    parser.add_argument(
        "--pretrained",
        choices=["none"] + [n for n in MODEL_TYPES if n != "random"],
        default="hardware",
        help="Historical pretrained model (default: hardware).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEARCH_SEED,
        help=f"Training seed (default: {SEARCH_SEED}).",
    )
    parser.add_argument(
        "--data",
        nargs="+",
        help="Benchmark results folders/ZIPs (default: <app folder>/results, e.g. llama/results).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output .tar.gz path (default: active-sampling/student-cluster/dist/<app folder>-weights-<slug>.tar.gz).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Write unpacked sampler files (config.json, space.json, pretrained.joblib) to this directory instead of a .tar.gz archive.",
    )
    args = parser.parse_args(argv)

    folder = APP_FOLDERS[args.app]
    if args.data is None:
        args.data = [str(REPO_ROOT / folder / "results")]

    if args.device:
        defaults = DEVICE_DEFAULTS[args.device]
        if args.arch is None:
            args.arch = defaults["arch"]
        if args.exclude is None:
            args.exclude = defaults["exclude"]

    if not args.exclude:
        parser.error("either --exclude REGEX or --device must be provided")

    try:
        re.compile(args.exclude, re.IGNORECASE)
    except re.error as error:
        parser.error(f"invalid --exclude regex: {error}")

    if args.model == "random" and args.pretrained != "none":
        parser.error("random sampling cannot correct a historical model")

    if args.output is not None and args.output_dir is not None:
        parser.error("--output and --output-dir are mutually exclusive")

    if args.output is None and args.output_dir is None:
        slug_source = args.device or args.exclude
        slug = sanitize_slug(slug_source)
        exclude_suffix = format_exclude_suffix(args.exclude_percent, args.exclude_seed)
        args.output = (
            REPO_ROOT / "active-sampling" / "student-cluster" / "dist"
            / f"{folder}-weights-{slug}-{args.pretrained}{exclude_suffix}.tar.gz"
        )
    return args


def main(argv=None):
    args = parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else None
    output_path = args.output.expanduser().resolve() if args.output else None

    all_runs = app_options(load_table(args.data, args.app, skip_invalid_json=True))
    all_platforms = set(all_runs["platform"].unique())

    filtered_runs = app_options(
        load_table(args.data, args.app, skip_invalid_json=True, exclude=args.exclude)
    )
    included_platforms = sorted(filtered_runs["platform"].unique())
    excluded_platforms = sorted(all_platforms - set(included_platforms))

    print("\n=== Training Split Summary ===")
    print(f"application:         {args.app}")
    print(f"exclude regex:       {args.exclude!r}")
    if args.exclude_percent:
        print(f"exclude percent:     {args.exclude_percent}% (seed={args.exclude_seed})")
    print(f"target arch:         {args.arch or 'all'}")
    print(f"included builds:     {len(filtered_runs)} across {len(included_platforms)} platform(s):")
    for plat in included_platforms:
        print(f"  + {plat}")
    if excluded_platforms:
        print(f"excluded platforms:  {len(excluded_platforms)}:")
        for plat in excluded_platforms:
            print(f"  - {plat}")
    else:
        print("excluded platforms:  0 (no existing training platform matched --exclude)")
    print()

    with TemporaryDirectory(prefix="dphpc-train-local-") as tmp:
        tmp_path = Path(tmp)
        sampler_dir = tmp_path / "sampler"
        prev_gp_log = os.environ.get("GP_WARNINGS_LOG")
        os.environ["GP_WARNINGS_LOG"] = str(tmp_path / "gp-warnings.log")
        try:
            prepare_argv = [
                "--app", args.app,
                "--device", "cpu" if args.device is None else "cuda",
                "--model", args.model,
                "--pretrained", args.pretrained,
                "--seed", str(args.seed),
                "--exclude", args.exclude,
                "--exclude-percent", str(args.exclude_percent),
                "--exclude-seed", str(args.exclude_seed),
                "--data", *args.data,
                "--output", str(sampler_dir),
            ]
            if args.arch:
                prepare_argv.extend(["--arch", args.arch])
            docker_sample.prepare(prepare_argv)
        finally:
            if prev_gp_log is None:
                os.environ.pop("GP_WARNINGS_LOG", None)
            else:
                os.environ["GP_WARNINGS_LOG"] = prev_gp_log

        config_path = sampler_dir / "config.json"
        config = json.loads(config_path.read_text())
        if config.get("pretrained_file"):
            old_pretrained = sampler_dir / config["pretrained_file"]
            named_pretrained = f"pretrained-{args.pretrained}.joblib"
            old_pretrained.replace(sampler_dir / named_pretrained)
            config["pretrained_file"] = named_pretrained
        config["versions"] = installed_versions()
        if args.arch:
            config["arch"] = args.arch
        if args.device:
            config["device_profile"] = args.device
        config_path.write_text(json.dumps(config, indent=2) + "\n")

        if output_dir is not None:
            import shutil

            output_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(sampler_dir.iterdir()):
                dest = output_dir / item.name
                tmp_dest = output_dir / f".{item.name}.tmp"
                shutil.copy2(item, tmp_dest)
                tmp_dest.replace(dest)
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_archive = output_path.with_name(output_path.name + ".tmp")
            try:
                with tarfile.open(tmp_archive, "w:gz") as tar:
                    for item in sorted(sampler_dir.iterdir()):
                        tar.add(item, arcname=item.name)
                tmp_archive.replace(output_path)
            finally:
                tmp_archive.unlink(missing_ok=True)

    print("\n=== Weights Ready ===")
    if output_dir is not None:
        print(f"directory: {output_dir}")
        print(f"versions:  {json.dumps(config['versions'])}")
    else:
        size_bytes = output_path.stat().st_size
        digest = sha256_file(output_path)
        print(f"archive:   {output_path}")
        print(f"size:      {size_bytes:,} bytes")
        print(f"sha256:    {digest}")
        print(f"versions:  {json.dumps(config['versions'])}")


if __name__ == "__main__":
    main()
