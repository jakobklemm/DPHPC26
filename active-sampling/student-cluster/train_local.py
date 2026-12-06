#!/usr/bin/env python3
"""Train the llama.cpp pretrained active-sampling model locally with one hardware excluded
and package weights + flag space into a single .tar.gz archive for S3 distribution."""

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
from ml import live_llama  # noqa: E402
from ml.load import app_options, load_table  # noqa: E402
from ml.models import MODEL_TYPES  # noqa: E402
from ml.search import SEARCH_SEED  # noqa: E402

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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
        default=[str(REPO_ROOT / "llama" / "results")],
        help="Benchmark results folders/ZIPs (default: llama/results).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output .tar.gz path (default: active-sampling/student-cluster/dist/llama-weights-<slug>.tar.gz).",
    )
    args = parser.parse_args(argv)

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

    if args.output is None:
        slug_source = args.device or args.exclude
        slug = sanitize_slug(slug_source)
        args.output = (
            REPO_ROOT / "active-sampling" / "student-cluster" / "dist" / f"llama-weights-{slug}.tar.gz"
        )
    return args


def main(argv=None):
    args = parse_args(argv)
    output_path = args.output.expanduser().resolve()

    all_runs = app_options(load_table(args.data, live_llama.APPLICATION, skip_invalid_json=True))
    all_platforms = set(all_runs["platform"].unique())

    filtered_runs = app_options(
        load_table(args.data, live_llama.APPLICATION, skip_invalid_json=True, exclude=args.exclude)
    )
    included_platforms = sorted(filtered_runs["platform"].unique())
    excluded_platforms = sorted(all_platforms - set(included_platforms))

    print("\n=== Training Split Summary ===")
    print(f"exclude regex:       {args.exclude!r}")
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
                "--model", args.model,
                "--pretrained", args.pretrained,
                "--seed", str(args.seed),
                "--exclude", args.exclude,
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
        config["versions"] = installed_versions()
        if args.arch:
            config["arch"] = args.arch
        if args.device:
            config["device_profile"] = args.device
        config_path.write_text(json.dumps(config, indent=2) + "\n")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_archive = output_path.with_name(output_path.name + ".tmp")
        try:
            with tarfile.open(tmp_archive, "w:gz") as tar:
                for item in sorted(sampler_dir.iterdir()):
                    tar.add(item, arcname=item.name)
            tmp_archive.replace(output_path)
        finally:
            tmp_archive.unlink(missing_ok=True)

    size_bytes = output_path.stat().st_size
    digest = sha256_file(output_path)
    device_hint = args.device or "<1080ti|2080ti|5060ti|gb10>"
    print("\n=== Weights Bundle Ready ===")
    print(f"archive:  {output_path}")
    print(f"size:     {size_bytes:,} bytes")
    print(f"sha256:   {digest}")
    print(f"versions: {json.dumps(config['versions'])}")
    print("\nNext steps:")
    print(f"  1. Upload {output_path.name} (and qwen2.5-3b-instruct-q4_k_m.gguf) to your public no-auth S3 bucket.")
    print("  2. On the cluster, ensure the Python venv matches these versions (one-time):")
    print(f"     ./active-sampling/student-cluster/setup_cluster.sh --versions-from <path-to-{output_path.name}>")
    print("  3. Submit the Slurm job:")
    model_flag = f" --model {args.model}" if args.model != "gaussian-process" else ""
    print(f"     ./active-sampling/student-cluster/submit.sh --device {device_hint}{model_flag} \\")
    print(f"       --weights-url https://<s3-bucket>/{output_path.name} \\")
    print("       --gguf-url https://<s3-bucket>/qwen2.5-3b-instruct-q4_k_m.gguf")
    print("     (pass --model <name> to override the local online active-sampling model at submit time)")


if __name__ == "__main__":
    main()
