"""FR3 Part D, D1: size and timing check of FMPE alpha = 1 at a 10M parameter budget on fr3_6d.

Trains 3 epochs (run fr3_6d_fmpe_p10000000_timing, not committed) with every other setting from
experiments/runs/fr3_6d_fmpe_e300_s0/config.json, while polling nvidia-smi once a second for the GPU memory
in use. Records the resolved width and parameter count, seconds per epoch (epochs 2-3; epoch 1 includes
warm-up), the peak memory nvidia-smi reports for the GPU (CUDA context and PyTorch's cache included, so an
upper bound on what the model needs), and the projected 300-epoch time.

    .venv/Scripts/python.exe experiments/check_fr3_partd_timing.py            # FMPE (D1)
    .venv/Scripts/python.exe experiments/check_fr3_partd_timing.py cfmpe      # cFMPE (D4), from fr3_6d_cfmpe_e300_s0
writes metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partd_timing{,_cfmpe}.json
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import train_conditional_fmpe as tc  # noqa: E402
from experiments import train_fmpe as tf  # noqa: E402

BUDGET = 10_000_000
EPOCHS = 3
METHODS = {  # method: (run name, 3M reference run, trainer, output suffix)
    'fmpe': ('fr3_6d_fmpe_p10000000_timing', 'fr3_6d_fmpe_e300_s0', 'experiments/train_fmpe.py', ''),
    'cfmpe': ('fr3_6d_cfmpe_p10000000_timing', 'fr3_6d_cfmpe_e300_s0', 'experiments/train_conditional_fmpe.py',
              '_cfmpe'),
}


def smi(query):
    r = subprocess.run(['nvidia-smi', f'--query-{query}', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True, check=True)
    return [l.strip() for l in r.stdout.splitlines() if l.strip()]


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else 'fmpe'
    RUN, ref, script, suffix = METHODS[method]
    OUT = ROOT / 'metrics' / 'analysis' / f'fr3_shared_ground_truth_convergence_seeds_partd_timing{suffix}.json'
    assert not smi('compute-apps=pid'), 'GPU not free'
    total = float(smi('gpu=memory.total')[0])
    cfg = json.loads((ROOT / 'experiments' / 'runs' / ref / 'config.json').read_text())
    dests = vars(tf.parse_args(['--problem', cfg['problem']]) if method == 'fmpe'
                 else tc.parse_args(['--problem', cfg['problem']])[1])
    argv = []
    for k in dests:
        if k in ('seed', 'data_seed', 'run_name', 'epochs', 'param_budget') or cfg.get(k) is None:
            continue
        argv += ['--' + k.replace('_', '-'), str(cfg[k])]
    argv += ['--param-budget', str(BUDGET), '--epochs', str(EPOCHS), '--seed', '0', '--data-seed', '0',
             '--run-name', RUN]
    print('[run]', ' '.join(argv), flush=True)
    proc = subprocess.Popen([sys.executable, '-u', script] + argv, cwd=ROOT)
    peak = 0.0
    while proc.poll() is None:
        peak = max(peak, float(smi('gpu=memory.used')[0]))
        time.sleep(1)
    assert proc.returncode == 0, proc.returncode
    run = ROOT / 'experiments' / 'runs' / RUN
    c = json.loads((run / 'config.json').read_text())
    import pandas as pd
    log = pd.read_csv(run / 'log.csv')
    per_epoch = log.seconds.diff().iloc[1:].mean()  # epochs 2..3 (seconds is cumulative)
    first = log.seconds.iloc[0]
    proj = first + per_epoch * 299
    out = {'method': method, 'run': RUN, 'reference_3m': ref, 'param_budget': BUDGET, 'blocks': c['blocks'], 'width': c['hidden_resolved'],
           'n_params': c['n_params'], 'epochs': EPOCHS, 'seconds_epoch1': float(first),
           'seconds_per_epoch': float(per_epoch), 'peak_gpu_memory_mib': peak, 'gpu_memory_total_mib': total,
           'peak_fraction': peak / total, 'projected_300_epoch_seconds': float(proj),
           'stop_projection_above_4h': bool(proj > 4 * 3600), 'stop_memory_within_10pct': bool(peak > 0.9 * total),
           'gpu': smi('gpu=name')[0], 'memory_source': 'nvidia-smi memory.used, polled every 1 s'}
    OUT.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
