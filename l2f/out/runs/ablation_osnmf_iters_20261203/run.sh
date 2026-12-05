#!/usr/bin/env bash
set -eu

# Run from the repository root. Repeat this command to resume completed jobs.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/home/brenn/venvs/l2f/bin/python
STUDY_OUT=l2f/out/runs/ablation_osnmf_iters_20261203
RUN_LOGS="$STUDY_OUT/logs"
mkdir -p "$RUN_LOGS"

"$PYTHON" l2f/sim/ablation.py \
    --study l2f/sim/ablation_osnmf_iters.txt \
    --build l2f/out/builds/py/E_nb200_wsl/src \
    --seeds 70 71 72 73 74 75 76 77 --jobs 4 \
    --steps 2000001 --delays 6 12 --episodes 100 --wp-episodes 50 \
    --out "$RUN_LOGS" >> "$RUN_LOGS/ablation_log.txt" 2>&1

"$PYTHON" l2f/sim/study_export.py --study-dir "$RUN_LOGS" \
    --out "$STUDY_OUT/results" >> "$RUN_LOGS/analysis_log.txt" 2>&1
"$PYTHON" l2f/sim/study_stats.py --study-dir "$RUN_LOGS" \
    --baseline osnmf_i30 --out "$STUDY_OUT/results/stats_vs_i30.csv" \
    >> "$RUN_LOGS/analysis_log.txt" 2>&1
