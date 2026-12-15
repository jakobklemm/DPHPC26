#!/usr/bin/env python3
"""Pause or abort a CPU measurement campaign (run.sh) while the laptop is busy with other work.

WSL only: Windows programs are invisible to Linux, so the external load is
    Windows total CPU (typeperf) - busy CPU of the WSL VM + other WSL processes.

- High external load while building  -> pause the campaign (SIGSTOP), continue (SIGCONT) when quiet.
- High external load while benchmarking (gmx mdrun, MILC su3_rhmd_hisq) -> abort, delete the unfinished run folder,
  and restart with `run.sh ... --resume` in the tmux session once the laptop is quiet again,
  so no measurement is taken under foreign load.

Usage (in its own tmux window):
    python3 cpu_measurement_scirpt/load_guard.py --app gromacs --mode random
"""
import argparse
import collections
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COUNTER = r"\Prozessor(_Total)\Prozessorzeit (%)"   # German Windows; English: \Processor(_Total)\% Processor Time
CLK = os.sysconf("SC_CLK_TCK")
# Command line parts of a running measurement (must be aborted, not paused): GROMACS, MILC
# (MILC: the binary with its input file; "--target su3_rhmd_hisq" of the build must not match)
BENCHMARKS = (" mdrun ", "/su3_rhmd_hisq bench.in")


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def windows_cpus():
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def windows_samples(interval):
    """Yield Windows total CPU in percent every `interval` seconds."""
    process = subprocess.Popen(["typeperf.exe", COUNTER, "-si", str(interval)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               encoding="latin-1")
    for line in process.stdout:
        fields = line.strip().strip('"').split('","')
        if len(fields) == 2:
            try:
                yield float(fields[1])
            except ValueError:
                pass   # header line
    raise RuntimeError(f"typeperf stopped; check the counter name {COUNTER!r}")


def wsl_busy_ticks():
    values = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    idle = values[3] + values[4]
    return sum(values[:8]) - idle


def processes():
    """pid -> (pgid, cpu ticks, command line) for all live processes."""
    result = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        fields = stat[stat.rfind(")") + 2:].split()
        result[int(entry.name)] = (int(fields[2]), int(fields[11]) + int(fields[12]), cmdline)
    return result


def campaign_group(procs, app):
    marker = f"cpu_measurement_scirpt/run.sh --app {app}"
    for pgid, _, cmdline in procs.values():
        if marker in cmdline:
            return pgid
    return None


def signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def clean_unfinished(results):
    """Delete run folders the runner never recorded and that have no benchmark.json."""
    known = set()
    for record_file in results.glob("*-executions.json"):
        known |= {r.get("results_directory") for r in json.loads(record_file.read_text())}
        for r in json.loads(record_file.read_text()):
            known |= {p.get("results_directory") for p in r.get("previous_attempts", [])}
    for folder in results.iterdir():
        if folder.is_dir() and folder.name[:4].isdigit() and folder.name not in known \
                and not (folder / "benchmark.json").exists():
            subprocess.run(["rm", "-rf", "--", str(folder)], check=True)
            log(f"deleted unfinished run folder {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--app", default="gromacs", choices=["gromacs", "milc"])
    parser.add_argument("--mode", default="random", choices=["sweep", "random", "both"])
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--tmux", default="gromacs", help="tmux target that runs run.sh")
    parser.add_argument("--high", type=float, default=2.5, help="external load (cores) that pauses/aborts")
    parser.add_argument("--high-window", type=int, default=30, help="seconds averaged for --high")
    parser.add_argument("--low", type=float, default=1.0, help="external load (cores) that counts as quiet")
    parser.add_argument("--quiet-window", type=int, default=600, help="quiet seconds before continuing")
    parser.add_argument("--interval", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true", help="only print the measured load")
    args = parser.parse_args()

    host = "".join(c if c.isalnum() or c in "_.-" else "_" for c in os.uname().nodename.split(".")[0])
    results = ROOT / "output" / "cpu-measurements" / host / args.app / "results"
    restart = f"sh cpu_measurement_scirpt/run.sh --app {args.app} --mode {args.mode}"
    if args.mode != "sweep":
        restart += f" --count {args.count}"
    restart += " --resume"

    cpus = windows_cpus()
    high_n = max(1, args.high_window // args.interval)
    quiet_n = max(1, args.quiet_window // args.interval)
    history = collections.deque(maxlen=max(high_n, quiet_n))
    state = "running"          # running | paused | aborted
    if campaign_group(processes(), args.app) is None:
        unfinished = [r for f in results.glob("*/*-executions.json") for r in json.loads(f.read_text())
                      if r.get("status") != "completed"]
        plans = {f.parent: len(json.loads(f.read_text())) for f in results.glob("*/*-plan.json")}
        recorded = {f.parent: len(json.loads(f.read_text())) for f in results.glob("*/*-executions.json")}
        if unfinished or any(recorded.get(d, 0) < n for d, n in plans.items()):
            state = "aborted"   # campaign stopped before finishing: start it once the laptop is quiet
    last_busy, last_procs, last_time = wsl_busy_ticks(), processes(), time.monotonic()
    log(f"guarding {args.app} ({cpus} logical CPUs): pause/abort above {args.high} external cores "
        f"over {args.high_window}s, continue after {args.quiet_window}s averaging below {args.low}; state {state}")

    for percent in windows_samples(args.interval):
        busy, procs, now = wsl_busy_ticks(), processes(), time.monotonic()
        elapsed = max(now - last_time, 0.5)
        pgid = campaign_group(procs, args.app)
        # CPU of live WSL processes outside the campaign (user's own WSL work counts as external)
        others = sum(ticks - last_procs[pid][1] for pid, (group, ticks, _) in procs.items()
                     if pid in last_procs and group != pgid and pid != os.getpid())
        wsl_cores = min((busy - last_busy) / CLK / elapsed, cpus)
        external = max(0.0, percent / 100 * cpus - wsl_cores + others / CLK / elapsed)
        last_busy, last_procs, last_time = busy, procs, now
        history.append(external)

        recent = list(history)[-high_n:]
        high = len(recent) == high_n and sum(recent) / high_n > args.high
        quiet = len(history) >= quiet_n and sum(list(history)[-quiet_n:]) / quiet_n < args.low
        benchmarking = pgid is not None and any(
            group == pgid and any(marker in cmd for marker in BENCHMARKS) for group, _, cmd in procs.values())

        if args.dry_run:
            log(f"windows {percent:5.1f}%  wsl {wsl_cores:5.2f} cores  external {external:5.2f} cores  "
                f"{'benchmark' if benchmarking else 'build/idle'}")
            continue

        if state == "running":
            if pgid is None:
                log("campaign not running anymore; guard exits")
                return 0
            if high and benchmarking:
                log(f"external load {sum(recent) / high_n:.1f} cores during benchmark: aborting")
                signal_group(pgid, signal.SIGTERM)
                for _ in range(30):
                    if campaign_group(processes(), args.app) is None:
                        break
                    time.sleep(1)
                else:
                    signal_group(pgid, signal.SIGKILL)
                    time.sleep(2)
                for folder in results.iterdir():
                    if folder.is_dir():
                        clean_unfinished(folder)
                state = "aborted"
                history.clear()
            elif high:
                log(f"external load {sum(recent) / high_n:.1f} cores during build: pausing")
                signal_group(pgid, signal.SIGSTOP)
                state = "paused"
                history.clear()
        elif quiet:
            if state == "paused":
                if pgid is None:
                    state = "aborted"
                else:
                    log("quiet again: continuing the build")
                    signal_group(pgid, signal.SIGCONT)
                    state = "running"
            if state == "aborted":
                log(f"quiet again: restarting with: {restart}")
                subprocess.run(["tmux", "send-keys", "-t", args.tmux, "C-u",
                                f"cd {shlex.quote(str(ROOT))} && {restart}", "Enter"], check=True)
                state = "running"
                history.clear()
                time.sleep(30)
                last_busy, last_procs, last_time = wsl_busy_ticks(), processes(), time.monotonic()
    return 0


if __name__ == "__main__":
    sys.exit(main())
