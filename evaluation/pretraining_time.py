#!/usr/bin/env python3
"""Sum the time spent gathering pretraining data, per application.

Walks {application}/results/**/build.json and adds up
build_time_seconds + benchmark_wall_seconds of every run.
Prints a breakdown per campaign (results subdirectory) and a total per
application.

Usage:
    python pretraining_time.py                  # llama gromacs milc warpx
    python pretraining_time.py llama milc       # selected applications
    python pretraining_time.py --csv out.csv    # also write the per-campaign table
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_APPS = ["llama", "gromacs", "milc", "warpx"]


def _num(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def collect(app: str) -> dict[str, dict]:
    """Per campaign: runs, summed build/benchmark seconds, runs missing a field."""
    results = ROOT / app / "results"
    campaigns: dict[str, dict] = defaultdict(
        lambda: {"runs": 0, "build_s": 0.0, "bench_s": 0.0,
                 "no_build": 0, "no_bench": 0, "unreadable": 0}
    )
    for path in sorted(results.rglob("build.json")):
        campaign = path.relative_to(results).parts[0]
        c = campaigns[campaign]
        c["runs"] += 1
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            c["unreadable"] += 1
            continue
        build = _num(data.get("build_time_seconds"))
        bench = _num(data.get("benchmark_wall_seconds"))
        if build is None:
            c["no_build"] += 1
        else:
            c["build_s"] += build
        if bench is None:
            c["no_bench"] += 1
        else:
            c["bench_s"] += bench
    return dict(campaigns)


def hms(seconds: float) -> str:
    h, rem = divmod(int(round(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}h{m:02d}m{s:02d}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("apps", nargs="*", default=DEFAULT_APPS)
    parser.add_argument("--csv", type=Path, help="write per-campaign rows to this CSV")
    args = parser.parse_args()

    rows = []
    totals = {}
    for app in args.apps:
        if not (ROOT / app / "results").is_dir():
            print(f"[skip] {app}: no results directory")
            continue
        campaigns = collect(app)
        print(f"\n=== {app}")
        print(f"  {'campaign':<42}{'runs':>6}{'build':>13}{'benchmark':>13}{'total':>13}  missing")
        t = {"runs": 0, "build_s": 0.0, "bench_s": 0.0}
        for name, c in sorted(campaigns.items()):
            total = c["build_s"] + c["bench_s"]
            missing = []
            if c["no_build"]:
                missing.append(f"{c['no_build']} build")
            if c["no_bench"]:
                missing.append(f"{c['no_bench']} bench")
            if c["unreadable"]:
                missing.append(f"{c['unreadable']} unreadable")
            print(f"  {name:<42}{c['runs']:>6}{hms(c['build_s']):>13}"
                  f"{hms(c['bench_s']):>13}{hms(total):>13}  {', '.join(missing)}")
            rows.append({"application": app, "campaign": name, "runs": c["runs"],
                         "build_seconds": round(c["build_s"], 3),
                         "benchmark_seconds": round(c["bench_s"], 3),
                         "total_seconds": round(total, 3),
                         "runs_missing_build_time": c["no_build"],
                         "runs_missing_benchmark_time": c["no_bench"],
                         "unreadable": c["unreadable"]})
            for k in t:
                t[k] += c[k]
        total = t["build_s"] + t["bench_s"]
        totals[app] = total
        print(f"  {'TOTAL':<42}{t['runs']:>6}{hms(t['build_s']):>13}"
              f"{hms(t['bench_s']):>13}{hms(total):>13}")

    print("\n=== pretraining data gathering time per application")
    for app, total in totals.items():
        print(f"  {app:<10}{total:>14.1f} s  = {total / 3600:8.2f} h  ({hms(total)})")
    grand = sum(totals.values())
    print(f"  {'all':<10}{grand:>14.1f} s  = {grand / 3600:8.2f} h  ({hms(grand)})")

    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
