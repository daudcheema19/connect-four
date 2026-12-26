#!/bin/bash
# Resume training until it is complete, then run every measurement. Safe to restart.
#   setsid nohup nice -n 10 scripts/run_all.sh runs/main > runs/main_all.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
.venv/bin/python -m c4.train "$1"
for part in moves elo baselines time first perfect; do
  [ -f "results/$(case $part in time) echo equal_time;; first) echo first_player;; perfect) echo versus_perfect;; *) echo $part;; esac).json" ] ||
    .venv/bin/python scripts/evaluate.py "$1" $part
done
.venv/bin/python scripts/make_figures.py
