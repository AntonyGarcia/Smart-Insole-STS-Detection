#!/usr/bin/env bash
# Full analysis of the paper, in order. Run from the repository root after the set-up in README.md.
# Trainings are long (several hundred LSTM runs and the nested search of ten models); a CUDA GPU is strongly recommended.
# Every training step skips runs that have already finished, so the script can be stopped and started again.
#   bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
JOBS="${JOBS:-8}"
step() { echo; echo "$(date '+%F %T') == $*"; }
mkdir -p results

step "session files from the dataset"
"$PY" tools/make_session_files.py

step "baselines: HAR classifier of the previous study (M_HAR), HGB stand-up classifier, pressure rule (scored, not reported)"
"$PY" baselines/b1_hgb_state.py
"$PY" baselines/b2_hgb_window.py -j "$JOBS"
"$PY" baselines/b3_load_rule.py

step "LSTM with the continuous target (M_ramp): leave-one-out, nested thresholds, one-foot inputs"
"$PY" tools/run_lstm_jobs.py loo nested ablation -j "$JOBS"

step "event-level scoring of the baselines and the LSTM"
"$PY" analysis/score_detectors.py

step "ML and DL models with base settings (reference for the tuned search)"
"$PY" comparison/train_models.py dl ml -j "$JOBS"
"$PY" comparison/score_models.py

step "tuned, strictly nested search of the ten ML and DL models"
"$PY" comparison/tune_models.py inner dl -j "$JOBS"
"$PY" comparison/tune_models.py inner ml -j "$JOBS"
"$PY" comparison/tune_select.py -j "$JOBS"
"$PY" comparison/tune_models.py final all -j "$JOBS"
"$PY" comparison/tune_analyse.py

step "channel search (genetic algorithm, nested)"
"$PY" comparison/ga_channels.py run -j "$JOBS"
"$PY" comparison/ga_channels.py analyse

step "one foot against both feet"
"$PY" comparison/feet_hgb.py -j "$JOBS"

step "results reported in the paper"
"$PY" comparison/paper_results.py

step "ALL DONE: results/paper_results.md"
