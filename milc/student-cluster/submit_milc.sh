#!/bin/bash
# Submit the MILC + QUDA GPU campaign for one GPU type from your own student-cluster account.
# Usage: bash /scratch/users/tlemagnan/milc-campaign/milc/student-cluster/submit_milc.sh <hw> [total] [jobs]
#   hw     2080ti | 5060ti | gb10 | 1080ti
#   total  measurements wanted (sweep + random), default 120
#   jobs   24 h jobs queued one after the other (each resumes where the previous stopped);
#          default from the measured time per configuration: 2080ti 2, 5060ti 3, gb10 1, 1080ti 2
# Account: dphpc (override: ACCOUNT=dphpc_4gpu bash submit_milc.sh 1080ti). Logs and results:
# /scratch/users/$USER/milc-gpu/{logs,results}. Check: squeue -u $USER ; tail -f the newest log.
set -e
HW=${1:?usage: submit_milc.sh <hw> [total] [jobs]}; TOTAL=${2:-120}
case $HW in 5060ti) J=3;; gb10) J=1;; 2080ti|1080ti) J=2;; *) echo "unknown GPU $HW (2080ti, 5060ti, gb10, 1080ti)"; exit 2;; esac
JOBS=${3:-$J}
S=/scratch/users/tlemagnan/milc-campaign
L=/scratch/users/$USER/milc-gpu/logs; mkdir -p $L
prev=
for i in $(seq $JOBS); do
    prev=$(sbatch --parsable -A ${ACCOUNT:-dphpc} --gpus=$HW:1 -t 24:00:00 ${prev:+--dependency=afterany:$prev} \
        -J milc-$HW -o $L/milc-$HW-%j.out $S/milc/student-cluster/campaign_node.sbatch $HW $TOTAL)
    echo "queued job $i/$JOBS: $prev"
done
