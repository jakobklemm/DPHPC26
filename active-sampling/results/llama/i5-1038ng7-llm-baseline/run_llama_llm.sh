#!/usr/bin/env bash
# GPT-6.2 Medium LLM baseline for llama.cpp on this laptop (Intel i5-1038NG7): the config of
# llm_baseline/GPT_6.2_Medium/llama/intel-i5-1038ng7.json built and measured with baselines/llama_local.py --custom,
# in the same image, model and way as the official baseline (run_benchmarks.sh), pp512 + tg128.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$HERE/repo"
OUT="$HERE/out/baseline"
IMG=llama-cpu-i5-none-gaussian-process
GGUF=/opt/gguf/qwen2.5-3b-instruct-q4_k_m.gguf
CONFIG=${CONFIG:-baselines/llm_fixed/GPT_6.2_Medium-fixed/llama/intel-i5-1038ng7.json}
mkdir -p "$OUT"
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

preflight
echo "=== $(date) llama LLM baseline"
docker run --rm -e CMAKE_GENERATOR=Ninja -v "$REPO:/repo:ro" -v "$OUT:/out" --entrypoint bash "$IMG" -c "
  set -e
  apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends git >/dev/null
  python3 /repo/baselines/llama_local.py --custom --config /repo/$CONFIG --device cpu --model $GGUF --workdir /tmp/llm \
    > /out/llm-baseline.log 2>&1"
echo "    exit=$? $(date)"
python3 - "$OUT/llm-baseline.log" "$OUT/llama_gpt62_i5-1038ng7.json" <<'PY'
import json, sys
text = open(sys.argv[1]).read()
start = text.rindex('\n[\n') + 1
data = json.loads(text[start:text.rindex(']') + 1])
assert len(data) == 2, data
json.dump(data, open(sys.argv[2], 'w'), indent=2)
for r in data: print(f"  pp{r['n_prompt']}/tg{r['n_gen']}: {r['avg_ts']:.2f} t/s, threads={r['n_threads']}")
PY
echo "=== $(date) done"
