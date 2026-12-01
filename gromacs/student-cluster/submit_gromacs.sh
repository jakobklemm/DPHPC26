#!/bin/bash
# Submit the GROMACS clang-CUDA GPU campaign for one GPU type from your own student-cluster account.
# Usage: bash /scratch/users/tlemagnan/gromacs-shared/student-cluster/submit_gromacs.sh <hw> [random=80] [jobs=2]
#   hw      2080ti
#   random  random configurations after the sweep (default 80, as on the 5060 Ti)
#   jobs    24 h jobs queued one after the other (each resumes where the previous stopped)
# Account: dphpc. Logs and results: /scratch/users/$USER/gromacs-gpu/{logs,results}.
set -e
HW=${1:?usage: submit_gromacs.sh <hw> [random] [jobs]}; COUNT=${2:-80}; JOBS=${3:-2}
case $HW in 2080ti) ;; *) echo "unknown GPU $HW (2080ti)"; exit 2;; esac
S=/scratch/users/tlemagnan/gromacs-shared
L=/scratch/users/$USER/gromacs-gpu/logs; mkdir -p $L
prev=
for i in $(seq $JOBS); do
    prev=$(sbatch --parsable -A ${ACCOUNT:-dphpc} --gpus=$HW:1 -t 24:00:00 ${prev:+--dependency=afterany:$prev} \
        -J gmx-$HW -o $L/gmx-$HW-%j.out $S/student-cluster/campaign_gromacs_node.sbatch $HW $COUNT)
    echo "queued job $i/$JOBS: $prev"
done
