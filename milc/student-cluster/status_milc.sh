#!/bin/bash
# Status of a MILC GPU campaign: queued/running jobs, progress per step, failed configurations, newest log, budget.
# Usage (on the student cluster): bash /scratch/users/tlemagnan/milc-campaign/milc/student-cluster/status_milc.sh [user]
U=${1:-$USER}; W=/scratch/users/$U/milc-gpu
echo "== jobs of $U ($(date))"; squeue -u $U -o "%i %j %T %M %L %N %R"
echo "== progress"
python3 - $W/results <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
if not root.exists():
    print("no results yet:", root); sys.exit()
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    runs = sorted(d.glob("2026*/build.json"))
    files = list(d.glob("*-executions.json"))
    if files:
        recs = json.loads(files[0].read_text())
        ok = sum(r["status"] == "completed" for r in recs); sk = sum(r["status"] == "skipped" for r in recs)
        print(f"{d.name}: {len(recs)} recorded, {ok} completed, {len(recs) - ok - sk} failed, {sk} skipped")
        for r in recs:
            if r["status"] == "skipped":
                print(f"   skipped: {r.get('skip_reason', '')}")
            elif r["status"] != "completed":
                b = json.loads((d / r["results_directory"] / "build.json").read_text())
                print(f"   failed {r['results_directory']}: {b.get('error', '?')[:160]}")
    elif runs:
        st = [json.loads(b.read_text()).get("status") for b in runs]
        print(f"{d.name}: {len(runs)} runs, {st.count('completed')} completed")
    for b in runs[-1:]:
        r = d / b.parent.name / "benchmark.json"
        if r.exists():
            x = json.loads(r.read_text())[0]
            print(f"   latest {b.parent.name}: {x['avg_trajectory_seconds']:.2f} s/trajectory, "
                  f"CG {x['cg_iterations'][0]}, plaquette {x['plaquettes'][0][0]:.6f}")
PY
LOG=$(ls -t $W/logs/*.out 2>/dev/null | head -1)
if [ -n "$LOG" ]; then
    echo "== $LOG"; grep -E "^(===|node |Execution|Retrying|Failed|done)" $LOG | tail -6
fi
[ "$U" = "$USER" ] && { echo "== budget"; bash -lc limits 2>/dev/null | grep -E "Course tag|dphpc"; }
