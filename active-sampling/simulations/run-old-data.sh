#!/usr/bin/env bash
# neither-fixed on the data of commit 4a2a825 (the data neither-fixed llama started on), from the sparse
# worktree ../../../DPHPC26-old-4a2a825 (ml code + results of that commit). Results go to this folder.
# Resumes like run.sh: finished sessions are skipped.
set -u
OLD=/home/sjoost/ETH/DPHPC/DPHPC26-old-4a2a825
HERE=/home/sjoost/ETH/DPHPC/DPHPC26/active-sampling/simulations
PY=/home/sjoost/ETH/DPHPC/DPHPC26/.venv/bin/python
JOBS=${JOBS:-12}
cd "$OLD"
declare -A PRE=([llama.cpp]="gromacs milc" [gromacs]="llama.cpp milc" [milc]="llama.cpp gromacs" [warpx]="llama.cpp gromacs milc")
for app in llama.cpp gromacs milc warpx; do
  name=$([ "$app" = llama.cpp ] && echo llama || echo "$app")
  output=$HERE/neither-fixed/$name
  echo "== neither-fixed $app ($(date '+%F %T'), data of 4a2a825)" | tee -a "$output.log"
  "$PY" active-sampling/simulate_approaches.py --approach neither-fixed --app "$app" \
      --steps 25 --initial 2 --seeds 3 --jobs "$JOBS" --output "$output" --pretrain-apps ${PRE[$app]} \
      --no-cold-starts --historical-fits 3 --fit-fraction 0.8 >> "$output.log" 2>&1 \
      || echo "   FAILED: see $output.log"
done
echo "done ($(date '+%F %T'))"
