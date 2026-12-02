"""Table and figure of the FR3 cosine vs constant learning-rate test (FMPE a=1 3M, fr3_6d, 50 epochs, val).

Reads the run folders and the val results written by experiments/run_fr3_fmpe_lr_schedule_test.sh;
nothing is trained or sampled here. Writes
    metrics/analysis/fr3_fmpe_lr_schedule_test.csv
    experiments/figures/fmpe/learning_curves/lr_schedule_test_fmpe_fr3_6d.{png,svg}
(refuses to overwrite the figure) and prints the table.

    .venv/Scripts/python.exe experiments/fr3_fmpe_lr_schedule_test.py
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'metrics' / 'results'
RUNS = ROOT / 'experiments' / 'runs'
FIG = ROOT / 'experiments' / 'figures' / 'fmpe' / 'learning_curves' / 'lr_schedule_test_fmpe_fr3_6d'
CSV = ROOT / 'metrics' / 'analysis' / 'fr3_fmpe_lr_schedule_test.csv'

ROWS = [  # label, run folder, val result
    ('cosine (committed), eval seed 0', 'fr3_6d_fmpe_s0', 'fr3_6d_fr3_6d_fmpe_s0_schedtest_eulerx64_val'),
    ('cosine (committed), eval seed 1', 'fr3_6d_fmpe_s0', 'fr3_6d_fr3_6d_fmpe_s0_schedtest_evalseed1_eulerx64_val'),
    ('constant', 'fr3_6d_fmpe_constlr_s0', 'fr3_6d_fr3_6d_fmpe_constlr_s0_eulerx64_val'),
]
METRICS = ['err_post_mean', 'err_post_median', 'err_resim_mean', 'pos_err_mm_median', 'pos_err_mm_p95',
           'rot_err_deg_median', 'rot_err_deg_p95', 'success_1mm_1deg', 'success_10mm_5deg',
           'joint_limit_violation', 'coverage_median']
COLOR = {'cosine': '#257de0', 'constant': '#f47230'}  # categorical slots 1 and 2
STYLE = {'cosine': '-', 'constant': '--'}


def flat(r):
    return {
        'err_post_mean': r['err_post']['mean'], 'err_post_median': r['err_post']['median'],
        'err_resim_mean': r['err_resim']['mean'],
        'pos_err_mm_median': r['pos_err_mm']['median'], 'pos_err_mm_p95': r['pos_err_mm']['p95'],
        'rot_err_deg_median': r['rot_err_deg']['median'], 'rot_err_deg_p95': r['rot_err_deg']['p95'],
        'success_1mm_1deg': r['success_rate']['1mm_1deg'], 'success_10mm_5deg': r['success_rate']['10mm_5deg'],
        'joint_limit_violation': r['joint_limit_violation_fraction'], 'coverage_median': r['coverage']['median'],
    }


def main():
    rows = []
    for label, run, res in ROWS:
        r = json.loads((RES / f'{res}.json').read_text(encoding='utf-8'))
        s = json.loads((RUNS / run / 'summary.json').read_text(encoding='utf-8'))
        log = pd.read_csv(RUNS / run / 'log.csv')
        rows.append({'row': label, 'run': run, 'result': res, 'train_seconds': s['train_seconds'],
                     'final_train_loss': s['train_loss'], 'final_val_loss': s['val_loss'],
                     'best_epoch': int(log.val_loss.idxmin()) + 1, **flat(r),
                     'redrawn_samples': r.get('n_redrawn_nonfinite'), 'gt_sha256': r.get('gt_sha256')})
    cos0, cos1, const = rows
    noise = {k: abs(cos1[k] - cos0[k]) for k in METRICS}
    for r in rows:
        for k in METRICS + ['final_val_loss', 'final_train_loss']:
            r[f'{k}_rel_vs_cosine_seed0'] = (r[k] - cos0[k]) / cos0[k]
    rows.append({'row': 'noise |seed 1 - seed 0| (cosine)', **noise})
    with open(CSV, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)

    for r in rows:
        print({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
    print('relative noise:', {k: f'{noise[k] / cos0[k]:.2%}' for k in METRICS})

    # figure
    if FIG.with_suffix('.png').exists() or FIG.with_suffix('.svg').exists():
        raise SystemExit(f'{FIG}.png/.svg exists already; not overwriting')
    logs = {'cosine': pd.read_csv(RUNS / 'fr3_6d_fmpe_s0' / 'log.csv'),
            'constant': pd.read_csv(RUNS / 'fr3_6d_fmpe_constlr_s0' / 'log.csv')}
    fig, ax = plt.subplots(3, 1, figsize=(7, 9.5), sharex=True, gridspec_kw={'height_ratios': [3, 3, 2]})
    lo = min(min(l.val_loss.min(), l.train_loss.min()) for l in logs.values())
    hi = max(max(l.val_loss.max(), l.train_loss.max()) for l in logs.values())
    for name, l in logs.items():
        ep = l.epoch + 1
        kw = dict(color=COLOR[name], ls=STYLE[name], lw=2)
        ax[0].plot(ep, l.val_loss, label=f'{name} learning rate', **kw)
        ax[1].plot(ep, l.train_loss, label=f'{name} learning rate', **kw)
        ax[2].plot(ep, l.lr, label=f'{name} learning rate', **kw)
    for a in ax[:2]:
        a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(lo * 0.97, hi * 1.03)
    ax[0].set_ylabel('validation flow-matching loss\n(velocity regression error, log scale)')
    ax[1].set_ylabel('training flow-matching loss\n(epoch mean, log scale)')
    ax[2].set_ylabel('learning rate at\nend of epoch')
    ax[2].set_xlabel('epoch (log scale)')
    ax[2].set_ylim(0, 1.1e-3)
    for a, t in zip(ax, ['(a) validation loss', '(b) training loss', '(c) learning rate']):
        a.set_title(t, loc='left', fontsize=10)
        a.grid(True, which='both', color='0.9', lw=0.6)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    ax[0].legend(frameon=False)
    fig.suptitle('FMPE α = 1, 3M parameters, fr3_6d: cosine vs constant learning rate\n'
                 '(training seed 0, 50 epochs; validation split = 20,000 held-out training-style samples)',
                 fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(FIG.with_suffix(f'.{ext}'), dpi=150)
    print('wrote', FIG)


if __name__ == '__main__':
    main()
