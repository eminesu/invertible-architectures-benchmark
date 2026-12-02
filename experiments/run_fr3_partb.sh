#!/usr/bin/env bash
# Part B of the FR3 shared-ground-truth task: training length of FMPE a=1 3M on fr3_6d, cosine schedule
# (docs/reports/*_fr3-shared-ground-truth-convergence-seeds.md). One GPU job at a time; finished steps skipped.
#
#   bash experiments/run_fr3_partb.sh b1      # validation noise of the committed 50-epoch run
#   bash experiments/run_fr3_partb.sh 75      # train + val-evaluate fr3_6d_fmpe_e75_s0
#   bash experiments/run_fr3_partb.sh 100     # train + val-evaluate fr3_6d_fmpe_e100_s0 (only if 75 beat 50)
#   bash experiments/run_fr3_partb.sh 150     # then 200: same, fr3_6d_fmpe_e150_s0 / e200_s0 (each only if the previous length won)
#   bash experiments/run_fr3_partb.sh test <run>   # test evaluation of the chosen length (calibration: Part C)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-.venv/Scripts/python.exe}"
[[ -x "$PY" ]] || PY=.venv/bin/python
R=metrics/results
export PYTHONIOENCODING=utf-8
bash scripts/install_fr3_ground_truth.sh

case "$1" in
  b1)
    [[ -f $R/fr3_6d_fr3_6d_fmpe_s0_partb_eulerx64_val.json ]] || "$PY" -u experiments/evaluate_fmpe.py fr3_6d_fmpe_s0 \
        --split val --solver euler:64 --device cuda --seed 0 --redraw-nonfinite --name fr3_6d_fmpe_s0_partb
    [[ -f $R/fr3_6d_fr3_6d_fmpe_s0_partb_evalseed1_eulerx64_val.json ]] || "$PY" -u experiments/evaluate_fmpe.py fr3_6d_fmpe_s0 \
        --split val --solver euler:64 --device cuda --seed 1 --redraw-nonfinite --name fr3_6d_fmpe_s0_partb_evalseed1
    ;;
  75|100|150|200|300)
    run=fr3_6d_fmpe_e$1_s0
    [[ -f experiments/runs/$run/model.pt ]] || "$PY" -u experiments/train_fmpe.py --problem fr3_6d --alpha 1 \
        --epochs "$1" --seed 0 --device cuda --run-name "$run"
    [[ -f $R/fr3_6d_${run}_eulerx64_val.json ]] || "$PY" -u experiments/evaluate_fmpe.py "$run" \
        --split val --solver euler:64 --device cuda --seed 0 --redraw-nonfinite
    ;;
  test)
    run=$2
    [[ -f $R/fr3_6d_${run}_eulerx64.json ]] || "$PY" -u experiments/evaluate_fmpe.py "$run" \
        --split test --solver euler:64 --device cuda --seed 0 --redraw-nonfinite
    ;;
esac
echo "[done $1] $(date +%H:%M:%S)"
