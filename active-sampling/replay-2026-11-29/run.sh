#!/usr/bin/env bash
# Overnight replay of all policies on MILC, WarpX and GROMACS (same settings as the llama run of 2026-11-25).
# One folder per application: <app>-all-policies.csv + sidecars, run.log, progress.log, backup/.
#
# Start from the repository root:
#   nohup bash active-sampling/replay-2026-11-29/run.sh > active-sampling/replay-2026-11-29/overnight.log 2>&1 &
# Rerunning the same command resumes: finished sessions are skipped.
#
# Targets and sessions (25 steps, 2 start builds; 21 local models, 20 historical models):
#   milc     1 target  (5800X, 249 builds): one machine, so cold start only; 10 seeds -> 21 x 10 = 210
#   warpx    2 targets (5800X 110, 3900X 75 builds):            21 x 3 + 20 x 20 = 463 each
#   gromacs  3 targets, GPU machines with clang-built GPU code only (--gpu-compiler clang; nvcc passed our
#            flags to the CPU code only): GB10 138, Xeon+5060Ti 93 (branch gromacs-5060ti-clang),
#            M1 Max CPU 120 builds (same branch): 463 each; the 3900X (24 builds, fewer than the budget)
#            is no target but trains the historical models
# Excluded everywhere: AMD Ryzen 7 5800X + Vulkan device (Davide's GPU); none of these apps has data from it yet.
set -u
cd "$(dirname "$0")/../.."
R=active-sampling/replay-2026-11-29
PY=.venv/bin/python
# Davide's GPU (5800X + Vulkan) is left out of every application; his CPU-only 5800X stays.
EXCLUDE="AMD Ryzen 7 5800X 8-Core Processor + Vulkan device"

run() {   # app seeds targets sessions-per-target [extra arguments]
    local app=$1 seeds=$2 targets=$3 per=$4
    shift 4
    local dir=$R/$app
    mkdir -p "$dir"
    echo "[$(date '+%a %H:%M')] $app: start"
    $PY active-sampling/run_all_policies.py --app "$app" --seeds "$seeds" --steps 25 --initial 2 --jobs 6 \
        --exclude-platform "$EXCLUDE" "$@" --output "$dir/$app-all-policies.csv" >> "$dir/run.log" 2>&1 &
    local pid=$!
    sleep 60
    $PY $R/monitor.py "$dir/$app-all-policies.csv" --targets "$targets" --per-target "$per" --every 10 \
        >> "$dir/progress.log" 2>&1 &
    wait $pid
    echo "[$(date '+%a %H:%M')] $app: exit code $?"
    wait
}

run milc 10 1 210
run warpx 3 2 463
run gromacs 3 3 463 --gpu-compiler clang
echo "[$(date '+%a %H:%M')] all done"
