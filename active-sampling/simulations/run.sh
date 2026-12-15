#!/usr/bin/env bash
# Simulation of the three transfer approaches on the measured builds (active-sampling/simulate_approaches.py).
# Every application is the target once per approach; a target is one of its platforms with > 25 builds.
#
#   1 fixed-application  pretrained on the same application on the other platforms
#   2 fixed-hardware     new application: pretrained on the other applications measured on the same platform
#   3 neither-fixed      new application on new hardware: pretrained on the other applications on the other
#                        platforms (nothing measured on the target platform; CPU-only and CUDA are two platforms)
#
# Training applications in approaches 2 and 3: WarpX (3 platforms only) is a target but never trained on,
# so llama.cpp, gromacs and MILC are each trained on the other two everywhere, not on WarpX only where it
# happens to be measured. WarpX is trained on llama.cpp, gromacs and MILC.
#
# Cold starts (pretrained none, 3 seeds of random start builds) do not depend on the approach: they run
# with approach 1 only. In every approach each pretrained model is fitted 3 times: fit 0 on all runs
# (the live fit), fits 1 and 2 on 80 % of every training platform (approaches 2 and 3: of every application
# on every platform). Session seed = fit; it also seeds the local model (random_state).
#
# JOBS=12 ./run.sh for more parallel sessions. Each run resumes if started again (same settings) and
# writes its log next to its results folder.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HERE=$ROOT/active-sampling/simulations
PY=$ROOT/.venv/bin/python
JOBS=${JOBS:-6}
TRAINING_APPS=(llama.cpp gromacs milc)   # never warpx
cd "$ROOT"

run() {  # run <approach> <app> [options...]
  local approach=$1 app=$2; shift 2
  local name=$([ "$app" = llama.cpp ] && echo llama || echo "$app")
  local output=$HERE/$approach/$name
  mkdir -p "$HERE/$approach"
  echo "== $approach $app ($(date '+%F %T'))"
  "$PY" active-sampling/simulate_approaches.py --approach "$approach" --app "$app" \
      --steps 25 --initial 2 --seeds 3 --jobs "$JOBS" --output "$output" "$@" \
      >> "$output.log" 2>&1 || echo "   FAILED: see $output.log"
}

others() {  # the training applications of a target: TRAINING_APPS without it
  local app
  for app in "${TRAINING_APPS[@]}"; do [ "$app" != "$1" ] && echo "$app"; done
}

FITS=(--historical-fits 3 --fit-fraction 0.8)
# fixed-application and fixed-hardware done 2026-12-06/07 (results zipped in <approach>/<app>/);
# fixed-hardware gromacs is rerun separately. Add them back here to rerun.
for approach in neither-fixed; do
  for app in llama.cpp gromacs milc warpx; do
    run "$approach" "$app" --pretrain-apps $(others "$app") --no-cold-starts "${FITS[@]}"
  done
done
echo "done ($(date '+%F %T'))"
