#!/usr/bin/env python3
"""One tab-separated row per active-sampling session, to paste into the Active Sampling Runs sheet.

    python3 active-sampling/student-cluster/session_rows.py /scratch/users/$USER/active-sampling/milc/results

Finds every session.json below the given folders. Columns: run_id, cpu, arch, gpu, surrogate_model, pretrained,
seed, steps (done/planned), failed builds, best performance (best.json: the final prediction's measurement when the
session finished, else the best measured build), unit, source of that value.
"""

import json
import re
import sys
from pathlib import Path

COLUMNS = ["run_id", "cpu", "arch", "gpu", "surrogate_model", "pretrained", "seed", "steps", "failed_builds",
           "best_performance", "unit", "best_source"]


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def row(session):
    folder = session.parent
    settings = read(session)
    steps = sorted(p for p in folder.iterdir() if p.is_dir() and re.fullmatch(r"\d{4}", p.name))
    system = read(steps[0] / "system.json") if steps else {}
    system = system.get("Discovered", system)  # real GPU names (the top level may only say "CUDA device")
    cpu = system.get("CPU Info", {})
    gpus = [f"{gpu.get('gpu', '?')} (cc {gpu.get('compute_cap', '?')})"
            for gpus in system.get("Accelerators", {}).get("Accelerators", {}).values() for gpu in gpus]
    failed = sum(read(step / "build.json").get("status") == "failed" for step in steps)
    best = read(folder / "best.json")
    performance = best.get("performance")
    return [folder.name, cpu.get("Model Name", ""), cpu.get("Architecture", ""), ", ".join(gpus),
            settings.get("model", ""), settings.get("pretrained", ""), str(settings.get("seed", "")),
            f"{len(steps)}/{settings.get('steps', '?')}", str(failed),
            f"{performance:.4f}" if isinstance(performance, (int, float)) else "", best.get("unit", ""),
            best.get("output_source", "")]


def main(folders):
    sessions = sorted(session for folder in folders for session in Path(folder).rglob("session.json"))
    print("\t".join(COLUMNS))
    for session in sessions:
        print("\t".join(row(session)))


if __name__ == "__main__":
    main(sys.argv[1:] or ["."])
