#!/bin/bash
# Status of a GROMACS GPU campaign: queued/running jobs, progress per step, failed configurations, newest log, budget.
# Usage (on the student cluster): bash /scratch/users/tlemagnan/gromacs-shared/student-cluster/status_gromacs.sh [user]
U=${1:-$USER}; W=/scratch/users/$U/gromacs-gpu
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
        ok = sum(r["status"] == "completed" for r in recs)
        print(f"{d.name}: {len(recs)} recorded, {ok} completed, {len(recs) - ok} failed")
        for r in recs:
            if r["status"] != "completed":
                b = d / r.get("results_directory", "") / "build.json"
                err = json.loads(b.read_text()).get("error", "?") if b.is_file() else "?"
                print(f"   failed {r.get('results_directory')}: {str(err)[:160]}")
    elif runs:
        st = [json.loads(b.read_text()).get("status") for b in runs]
        print(f"{d.name}: {len(runs)} runs, {st.count('completed')} completed")
    for b in runs[-1:]:
        r = b.parent / "benchmark.json"
        if r.exists():
            x = json.loads(r.read_text())
            print(f"   latest {b.parent.name}: {x.get('mean', 0):.1f} ns/day")
PY
LOG=$(ls -t $W/logs/*.out 2>/dev/null | head -1)
if [ -n "$LOG" ]; then
    echo "== $LOG"; grep -E "^(===|node |Execution|Retrying|Failed|done|sweep|random)" $LOG | tail -6 | cut -c1-160
fi
[ "$U" = "$USER" ] && { echo "== budget"; bash -lc limits 2>/dev/null | grep -E "Course tag|dphpc"; }
