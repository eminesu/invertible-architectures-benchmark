#!/usr/bin/env bash
# Re-score the in-scope FR3 models on the verified, shared ground truth (metrics/ground_truth/fr3/),
# with the settings of their committed test results, under a _gtcheck name (nothing committed is
# overwritten). One GPU job at a time, in the task order: FMPE a=1 3M, FMPE a=0 3M, FMPE a=1 1M, cFMPE.
#
#   bash experiments/run_fr3_gtcheck.sh            # PY defaults to the project .venv
#
# Finished results are skipped, so the script can be restarted.

set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-.venv/Scripts/python.exe}"
[[ -x "$PY" ]] || PY=.venv/bin/python
RESULTS=metrics/results

bash scripts/install_fr3_ground_truth.sh

for r in fmpe_s0 fmpe_a0_s0 fmpe_p1000000_s0; do
    for t in fr3_6d fr3_5d; do
        run="${t}_${r}"
        out="$RESULTS/${t}_${run}_gtcheck_eulerx64.json"
        if [[ -f "$out" ]]; then echo "[skip] $out"; continue; fi
        echo "[gtcheck] $run  $(date +%H:%M:%S)"
        "$PY" -u experiments/evaluate_fmpe.py "$run" --solver euler:64 --device cuda --seed 0 \
            --redraw-nonfinite --name "${run}_gtcheck"
    done
done
for t in fr3_6d fr3_5d; do
    run="${t}_cfmpe_s0"
    out="$RESULTS/${t}_${run}_gtcheck_width1-1-1-1-1-1-1_eulerx64.json"
    if [[ -f "$out" ]]; then echo "[skip] $out"; else
        echo "[gtcheck] $run  $(date +%H:%M:%S)"
        "$PY" -u experiments/evaluate_conditional_fmpe.py "$run" --split test --device cuda --threads 4 \
            --seed 0 --solver euler:64 --chunk 8192 --redraw-nonfinite --name "${run}_gtcheck"
    fi
done
echo "[done] $(date +%H:%M:%S)"
