#!/usr/bin/env bash
# MILC CPU on this laptop (Intel i5-1038NG7): official + LLM (GPT-6.2 Medium) baselines and 6 active-sampling
# sessions (2 model pairs x seeds 0,1,42), one after another so runs never share the CPU.
# Same logic as run_gromacs.sh / run_benchmarks.sh. Rerunning skips finished baselines and sessions (.done);
# an interrupted session restarts from step 1.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$HERE/repo"            # master checkout the images were built from (92270fad8)
OUT="$HERE/out-milc"
mkdir -p "$OUT/baseline"

GP_IMG=milc-cpu-i5-none-gaussian-process
SMAC_IMG=milc-cpu-i5-no-hardware-random-forest-smac-forest
LLM_CONFIG=llm_baseline/GPT_6.2_Medium/milc/intel-i5-1038ng7.json

host_busy_pct() {  # CPU % of all host processes except Docker's VM, sampled over 10 s
  top -l 2 -s 10 -stats cpu,command | awk '/^%CPU/ {n++; next} n==2 && $0 !~ /Virtualiz|com.apple.Virtua|Docker|^top/ {s+=$1} END {printf "%d", s}'
}
preflight() {
  local watts batt limit busy said="" waited=0
  while true; do
    watts=$(pmset -g ac | awk -F'= ' '/Wattage/ {print $2+0}')
    batt=$(pmset -g batt | grep -o '[0-9]*%' | head -1 | tr -d %)
    limit=$(pmset -g therm | awk -F'= ' '/CPU_Speed_Limit/ {print $2+0}')
    busy=$(host_busy_pct)
    if [ "${watts:-0}" -ge 60 ] && [ "${batt:-0}" -ge 50 ] && [ "${limit:-100}" -ge 100 ] && [ "${busy:-999}" -le "${BG_LIMIT:-40}" ]; then
      echo "PREFLIGHT OK $(date): charger=${watts}W battery=${batt}% speed_limit=${limit}% background_cpu=${busy}%"
      return 0
    fi
    [ -z "$said" ] && echo "PREFLIGHT WAITING $(date): charger=${watts:-none}W battery=${batt}% speed_limit=${limit}% background_cpu=${busy}% (need >=60W, >=50%, 100%, <=${BG_LIMIT:-40}%)"
    said=1
    { [ "${watts:-0}" -ge 60 ] && [ "${limit:-100}" -ge 100 ]; } && waited=$((waited + 1))   # count only time on a charger, unthrottled
    if [ "$waited" -ge "${MAX_WAIT:-20}" ] && [ "${watts:-0}" -ge 60 ] && [ "${limit:-100}" -ge 100 ]; then
      echo "PREFLIGHT OK (BUSY, waited ${waited} min) $(date): charger=${watts}W battery=${batt}% speed_limit=${limit}% background_cpu=${busy}%"
      return 0
    fi
    sleep 60
  done
}

# 1) Baselines with the repo's baselines/milc_baseline.py (--device cpu: 8^4 lattice, 5 measured runs, as the sessions),
#    each in its own container so a failing LLM build cannot take the official result with it.
for variant in official "$LLM_CONFIG"; do
  tag=$([ "$variant" = official ] && echo official || echo llm)
  if [ -f "$OUT/baseline/.done-$tag" ]; then echo "skip baseline $tag (done)"; continue; fi
  preflight
  echo "=== $(date) baseline $tag"
  docker run --rm -v "$REPO:/repo:ro" -v "$OUT/baseline:/out" --entrypoint python3 "$GP_IMG" \
    /repo/baselines/milc_baseline.py --device cpu --name i5-1038ng7 --output-root /out "$([ "$variant" = official ] && echo official || echo "/repo/$variant")" \
    > "$OUT/baseline/baseline-$tag.log" 2>&1
  rc=$?
  echo "    exit=$rc $(date) $(tail -1 "$OUT/baseline/baseline-$tag.log")"
  touch "$OUT/baseline/.done-$tag"   # a failed build is a result too (as GB10's LLM config); log kept
done

# 2) Active sampling: 25 steps, 2 initial (image defaults, same as the other hardware and llama/gromacs here)
for pair in "no-hardware-random-forest__smac-forest:$SMAC_IMG" "none__gaussian-process:$GP_IMG"; do
  name="${pair%%:*}"; img="${pair#*:}"
  for seed in 0 1 42; do
    dir="$OUT/$name/seed-$seed"
    if [ -f "$dir/.done" ]; then echo "skip $name seed $seed (done)"; continue; fi
    preflight
    rm -rf "$dir"; mkdir -p "$dir"
    echo "=== $(date) $name seed $seed"
    docker run --rm -v "$dir:/data" "$img" --steps 25 --initial 2 --seed "$seed" > "$dir/session.log" 2>&1
    rc=$?
    echo "    exit=$rc $(date)"
    [ "$rc" = 0 ] && touch "$dir/.done"
  done
done
echo "=== $(date) all done"
