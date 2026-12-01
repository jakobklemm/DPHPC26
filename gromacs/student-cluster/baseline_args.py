#!/usr/bin/env python3
"""Print gromacs_gpu_bench-profile.py arguments for the sweep baseline (entry 0) of a flag catalog on this host.
Usage: baseline_args.py <flags-file> <cuda-arch>   -> one argument per line, for `mapfile`.
"""
import importlib.util, json, sys
from pathlib import Path

flags_file, arch = Path(sys.argv[1]).resolve(), sys.argv[2]
G = flags_file.parent   # the runner scripts live next to the catalogs (gromacs/)
sys.path.insert(0, str(G))
spec = importlib.util.spec_from_file_location("runner", G / "gromacs_gpu_bench-random.py")
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
import filter_gromacs_performance_flags as f

architecture, features = f.cpu_info()
options = f.filter_catalog(json.loads(flags_file.read_text()), architecture, features, "cuda")
config = runner.execution_plan(options, "cuda", arch, "sweep")[0]["config"]
for name, value in config["cmake"].items():
    print("--cmake-arg"); print(f"{name}={value}")
for value in config["compiler_flags"].values():
    print(f"--compiler-flag={value}")
for value in config.get("cuda_flags", {}).values():
    print(f"--cuda-flag={value}")
