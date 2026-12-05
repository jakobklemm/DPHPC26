"""Capture container-visible hardware/toolchains in the ML system.json schema."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def command_output(command):
    """Optional discovery tools must not prevent CPU-only setup."""
    if not shutil.which(command[0]):
        return None
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True,
                              timeout=30, env={**os.environ, "LC_ALL": "C"}).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        print(f"system discovery: {' '.join(command)} failed: {error}", file=sys.stderr)
        return None


# macOS has no lscpu: arm64 features from sysctl hw.optional, as the measurement scripts read them
# (<app>/filter_<app>_performance_flags.py DARWIN_FEATURES)
DARWIN_FEATURES = {
    "neon": ("fp", "asimd"), "arm.FEAT_FP16": ("fphp", "asimdhp"), "arm.FEAT_DotProd": ("asimddp",),
    "arm.FEAT_I8MM": ("i8mm",), "arm.FEAT_BF16": ("bf16",), "arm.FEAT_FHM": ("asimdfhm",),
    "arm.FEAT_RDM": ("asimdrdm",), "arm.FEAT_LSE": ("atomics",), "arm.FEAT_LRCPC": ("lrcpc",),
    "arm.FEAT_CRC32": ("crc32",), "arm.FEAT_AES": ("aes",), "arm.FEAT_SHA256": ("sha2",),
    "arm.FEAT_SHA3": ("sha3",), "arm.FEAT_SME": ("sme",), "arm.FEAT_SME2": ("sme2",),
}


def cpu_info():
    """CPU as the measurement scripts record it (cpu_info and cpu_model_name of
    <app>/filter_<app>_performance_flags.py), so that a live machine gets the platform name and hardware
    features of its own measurements: the architecture of platform.machine(), the model name from sysctl
    (macOS) or the FIRST "Model name" of lscpu (machines with two core types such as the GB10 list one per
    type), and the flags of every core type."""
    cpu = {"Architecture": platform.machine().lower(), "Model Name": "unknown"}
    if platform.system() == "Darwin":
        cpu["Model Name"] = command_output(["sysctl", "-n", "machdep.cpu.brand_string"]) or "unknown"
        if cpu["Architecture"] in {"x86_64", "amd64"}:
            output = command_output(["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"]) or ""
            aliases = {"sse3": "pni", "avx1_0": "avx"}
            features = {aliases.get(flag, flag) for flag in output.lower().replace(".", "_").split()}
        else:
            features = set()
            for line in (command_output(["sysctl", "hw.optional"]) or "").splitlines():
                key, _, value = line.partition(":")
                names = DARWIN_FEATURES.get(key.strip().removeprefix("hw.optional."))
                if names and value.strip() == "1":
                    features.update(names)
    else:
        output = command_output(["lscpu"])
        if output is None:
            return cpu
        features, names = set(), []
        for line in output.splitlines():
            key, _, value = line.partition(":")
            key = key.strip().lower()
            if key == "model name":
                names.append(value.strip())
            elif key in {"flags", "features"}:
                features.update(value.lower().split())
        cpu["Model Name"] = names[0] if names else "unknown"
    if features:
        cpu["Flags"] = sorted(features)
    return cpu


def discover():
    system = {"CPU Info": cpu_info(), "Compilers": {}, "GPU Backends": {}}
    for language, names in {"c": ("gcc", "clang", "icx", "icc"),
                            "cxx": ("g++", "clang++", "icpx", "icpc")}.items():
        system["Compilers"][language] = {}
        for name in names:
            output = command_output([name, "--version"])
            # Failed probes are unknown, not evidence that compilation is impossible.
            if output:
                system["Compilers"][language][name] = output.splitlines()[0]
            elif not shutil.which(name):
                system["Compilers"][language][name] = "not found"

    # A toolkit is distinct from GPU visibility. Record both independently.
    nvcc = command_output(["nvcc", "--version"])
    if nvcc:
        system["GPU Backends"]["CUDA"] = {"version": nvcc}
    vulkan = command_output(["vulkaninfo", "--summary"])
    if vulkan:
        system["GPU Backends"]["Vulkan"] = {"version": vulkan}

    gpus = []
    if shutil.which("nvidia-smi"):
        output = command_output(["nvidia-smi", "--query-gpu=name,compute_cap",
                                 "--format=csv,noheader,nounits"])
        if output is None:
            # Preserve unknown GPU count if the driver cannot be queried.
            return system
        try:
            for name, capability in csv.reader(output.splitlines(), skipinitialspace=True):
                gpus.append({"gpu": name.strip(), "compute_cap": float(capability)})
        except ValueError:
            print("system discovery: unrecognized NVIDIA GPU query output", file=sys.stderr)
            return system
    system["Accelerators"] = {"Accelerators": {"nvidia": gpus}}
    return system


def default_device(system):
    """cuda with a CUDA toolkit and a visible NVIDIA GPU, otherwise cpu. Reads a discovery (backend "CUDA",
    from nvcc) and a measurement snapshot (backend "Cuda", <app>/*_bench-random.py) alike; a snapshot of
    as_measured keeps the device it was written for (the full discovery under "Discovered" is not read)."""
    backends = {name.lower(): record for name, record in (system.get("GPU Backends") or {}).items()}
    gpus = (system.get("Accelerators", {}).get("Accelerators") or {}).get("nvidia") or []
    return "cuda" if (backends.get("cuda") or {}).get("version") and gpus else "cpu"


def as_measured(system, device):
    """The machine as a measurement script records it for `device` (llama/llama_gpu_bench-random.py and the
    other <app>/*_bench-random.py): the CPU, clang as compiler, the GPU only for a CUDA run, as "CUDA device"
    with its compute capability. A live session uses it for its platform name and hardware features, so a CPU
    session on a GPU machine is the CPU platform and every session matches the measurements of its
    platform. The full discovery stays under "Discovered"."""
    system = system.get("Discovered", system)   # idempotent: always from the full discovery
    measured = {"CPU Info": dict(system.get("CPU Info", {})),
                "Compilers": {"c": {"clang": "installed"}, "cxx": {"clang++": "installed"}},
                "GPU Backends": {} if device == "cpu" else {device.capitalize(): {"version": "enabled"}},
                "Accelerators": {"Accelerators": {}}}
    if device == "cuda":
        gpus = (system.get("Accelerators", {}).get("Accelerators") or {}).get("nvidia") or []
        if not gpus:
            raise ValueError("CUDA session without a visible NVIDIA GPU (nvidia-smi)")
        measured["Accelerators"]["Accelerators"]["nvidia"] = [
            {"gpu": "CUDA device", "compute_cap": gpus[0]["compute_cap"]}]
    measured["Discovered"] = system
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="describe the machine as a measurement on this device records it (as_measured; "
                             "auto: cuda with a visible NVIDIA GPU and nvcc); the full discovery stays under "
                             "\"Discovered\", so live sessions can still choose another device")
    args = parser.parse_args()
    discovered = discover()
    device = default_device(discovered) if args.device == "auto" else args.device
    try:
        system = as_measured(discovered, device)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(system, indent=2) + "\n")
    temporary.replace(args.output)
    print(f"System information ({device}) written to {args.output}")


if __name__ == "__main__":
    main()
