#!/bin/sh
# xp_run.sh EXP TASK: one xp_sim job unless its result exists
cd "$(dirname "$0")"
[ -e "results/xp/$1/bge__$2.json" ] && exit 0
OMP_NUM_THREADS=2 ../.venv/bin/python xp_sim.py "$1" "$2" --threads 2 > /dev/null 2>> results/xp_err.log || echo "$1 $2" >> results/xp_failed.txt
