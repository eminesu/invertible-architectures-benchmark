#!/usr/bin/env bash
# FR3 cosine vs constant learning rate (FMPE a=1 3M, fr3_6d, 50 epochs), one GPU job at a time.
# Report: docs/reports/*_fr3-fmpe-lr-schedule-test.md. Finished steps are skipped.
#
#   bash experiments/run_fr3_fmpe_lr_schedule_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/Scripts/python.exe}"
[[ -x "$PY" ]] || PY=.venv/bin/python
R=metrics/results
export PYTHONIOENCODING=utf-8

bash scripts/install_fr3_ground_truth.sh

# validation noise of the committed cosine run (eval seeds 0 and 1)
[[ -f $R/fr3_6d_fr3_6d_fmpe_s0_schedtest_eulerx64_val.json ]] || "$PY" -u experiments/evaluate_fmpe.py fr3_6d_fmpe_s0 \
    --split val --solver euler:64 --device cuda --seed 0 --redraw-nonfinite --name fr3_6d_fmpe_s0_schedtest
[[ -f $R/fr3_6d_fr3_6d_fmpe_s0_schedtest_evalseed1_eulerx64_val.json ]] || "$PY" -u experiments/evaluate_fmpe.py fr3_6d_fmpe_s0 \
    --split val --solver euler:64 --device cuda --seed 1 --redraw-nonfinite --name fr3_6d_fmpe_s0_schedtest_evalseed1

# constant learning rate, everything else as experiments/runs/fr3_6d_fmpe_s0/config.json
[[ -f experiments/runs/fr3_6d_fmpe_constlr_s0/model.pt ]] || "$PY" -u experiments/train_fmpe.py --problem fr3_6d \
    --alpha 1 --epochs 50 --seed 0 --device cuda --schedule constant --run-name fr3_6d_fmpe_constlr_s0
[[ -f $R/fr3_6d_fr3_6d_fmpe_constlr_s0_eulerx64_val.json ]] || "$PY" -u experiments/evaluate_fmpe.py fr3_6d_fmpe_constlr_s0 \
    --split val --solver euler:64 --device cuda --seed 0 --redraw-nonfinite
echo "[done] $(date +%H:%M:%S)"
