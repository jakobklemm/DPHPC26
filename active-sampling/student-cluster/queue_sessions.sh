#!/usr/bin/env bash
# Feed a list of active-sampling sessions to Slurm on the login node: the dphpc QOS allows only 1 running and
# 3 submitted jobs per user, so this submits the next session whenever a slot is free.
#
#   nohup setsid ./active-sampling/student-cluster/queue_sessions.sh <queue-file> > <log> 2>&1 &
#
# Queue file: one session per line, "<app> <device> <pretrained> <model> <seed> [extra submit.sh options]",
# e.g. "milc 2080ti none gaussian-process 0"; '#' starts a comment. A submitted line is removed from the file
# and appended to <queue-file>.submitted with its job id, so the file can be edited while this runs.
# Stops when the queue is empty, or when a session job failed within 15 minutes (setup problem: check its log).
# Runs on the login node, which reboots Sunday at midnight: restart it then with the same command.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUEUE="${1:?usage: queue_sessions.sh <queue-file>}"
DONE="$QUEUE.submitted"
MAX_SUBMITTED="${MAX_SUBMITTED:-3}"
INTERVAL="${INTERVAL:-300}"

log() { echo "$(date -Is) $*"; }

early_failure() {
    # A submitted session job that ended FAILED/CANCELLED/NODE_FAIL/OOM after less than 15 minutes
    [[ -f "$DONE" ]] || return 1
    local ids
    ids=$(awk '{print $1}' "$DONE" | paste -sd, -)
    [[ -n "$ids" ]] || return 1
    sacct -X -n -P -j "$ids" -o JobID,State,ElapsedRaw 2>/dev/null |
        awk -F'|' '$2 ~ /FAILED|CANCELLED|NODE_FAIL|OUT_OF_MEMORY/ && $3 < 900 {found=1; print "early failure: job " $1 " " $2 " after " $3 " s"} END {exit !found}'
}

log "queue runner started: $QUEUE (max $MAX_SUBMITTED submitted jobs, every $INTERVAL s)"
while true; do
    if early_failure; then
        log "STOPPED: a session failed early; fix it, then restart this script"
        exit 1
    fi
    next=$(grep -v -E '^\s*(#|$)' "$QUEUE" | head -1 || true)
    if [[ -z "$next" ]]; then
        log "queue empty, done"
        exit 0
    fi
    submitted=$(squeue -h -u "$USER" | wc -l)
    if (( submitted < MAX_SUBMITTED )); then
        read -r app device pretrained model seed extra <<< "$next"
        # shellcheck disable=SC2086
        if out=$("$SCRIPT_DIR/submit.sh" --app "$app" --device "$device" --pretrained "$pretrained" \
                 --model "$model" --seed "$seed" $extra 2>&1); then
            job=$(grep -oE 'Submitted batch job [0-9]+' <<< "$out" | awk '{print $4}')
            echo "$job $next" >> "$DONE"
            # drop the first matching line only
            awk -v line="$next" '!done && $0 == line {done=1; next} {print}' "$QUEUE" > "$QUEUE.tmp" && mv "$QUEUE.tmp" "$QUEUE"
            log "submitted job $job: $next"
            continue
        fi
        log "submit failed for '$next': $out"
    fi
    sleep "$INTERVAL"
done
