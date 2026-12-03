"""Tables 14-16 and the model comparisons of FR3 Part C (three model seeds on fixed training data), from
metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_pair<N>.json (experiments/run_fr3_partc.py).

    .venv/Scripts/python.exe experiments/fr3_partc_report.py

Writes metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_{data,seeds,summary,comparisons}.csv.
Std is the sample standard deviation over the three seeds (ddof = 1); the range is max - min.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'metrics' / 'analysis'
PREFIX = 'fr3_shared_ground_truth_convergence_seeds_partc'
ORACLE_NOISE = 5e-4  # Err_post
METRICS = ['err_post_mean', 'err_post_median', 'err_resim_mean', 'pos_err_mm_median', 'pos_err_mm_p95',
           'rot_err_deg_median', 'rot_err_deg_p95', 'success_1mm_1deg', 'success_10mm_5deg',
           'joint_limit_violation', 'coverage_median', 'redrawn_samples']
TRAIN = ['train_seconds', 'final_train_loss', 'final_val_loss', 'gap_val_minus_train', 'best_epoch']
# (task, label, pair a, pair b): a vs b
COMPARISONS = [(task, label, a, b) for task, (p1, p0, pc, p1m) in (('fr3_6d', (1, 3, 5, 7)), ('fr3_5d', (2, 4, 6, 8)))
               for label, a, b in (('FMPE α = 1 vs α = 0 (3M)', p1, p0), ('FMPE α = 1: 3M vs 1M', p1, p1m),
                                   ('FMPE α = 1 (3M) vs cFMPE', p1, pc))]


def pairs():
    out = {}
    for p in sorted(OUT.glob(f'{PREFIX}_pair*.json')):
        s = json.loads(p.read_text(encoding='utf-8'))
        out[s['pair']] = s
    return out


def main():
    ps = pairs()
    data, seeds, summary = [], [], []
    for n, s in ps.items():
        base = {'pair': n, 'model': s['model'], 'task': s['task'], 'epochs': s['epochs']}
        for r in s['seeds']:
            d = r.get('data_sha256', {})
            data.append({**base, 'seed': r['seed'], 'data_seed': r['data_seed'], 'run': r['run'],
                         'train_sha256': d.get('train'), 'val_sha256': d.get('val'),
                         'identical_to_seed0': 'yes' if r.get('data_identical_to_seed0') else 'no'})
            seeds.append({**base, 'seed': r['seed'], 'run': r['run'], **{k: r.get(k) for k in TRAIN},
                          'flags': '; '.join(r.get('flags', [])) or '',
                          'config_diff': json.dumps(r.get('config_diff', {})) if r['seed'] else '',
                          **{k: r.get(k) for k in METRICS}, 'gt_sha256': r.get('gt_sha256')})
        done = [r for r in s['seeds'] if 'err_post_mean' in r]
        if len(done) == 3:
            row = {**base, 'n_seeds': 3}
            for k in METRICS:
                v = np.array([r[k] for r in done], float)
                row[f'{k}_mean'], row[f'{k}_std'] = v.mean(), v.std(ddof=1)
            ep = np.array([r['err_post_mean'] for r in done])
            pos = np.array([r['pos_err_mm_median'] for r in done])
            row.update(err_post_range=ep.max() - ep.min(), err_post_range_above_oracle_noise=bool(np.ptp(ep) > ORACLE_NOISE),
                       pos_err_mm_median_range=pos.max() - pos.min(),
                       train_seconds_total_new_seeds=sum(r['train_seconds'] for r in done if r['seed']))
            summary.append(row)
    pd.DataFrame(data).to_csv(OUT / f'{PREFIX}_data.csv', index=False)
    pd.DataFrame(seeds).to_csv(OUT / f'{PREFIX}_seeds.csv', index=False)
    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / f'{PREFIX}_summary.csv', index=False)

    comp = []
    by = {r['pair']: r for r in summary}
    for task, label, a, b in COMPARISONS:
        if a not in by or b not in by:
            continue
        for k, rk in (('err_post_mean', 'err_post_range'), ('pos_err_mm_median', 'pos_err_mm_median_range')):
            diff = by[a][f'{k}_mean'] - by[b][f'{k}_mean']
            thr = max(by[a][rk], by[b][rk])
            comp.append({'task': task, 'comparison': label, 'pair_a': a, 'pair_b': b, 'metric': k,
                         'mean_a': by[a][f'{k}_mean'], 'mean_b': by[b][f'{k}_mean'], 'difference_a_minus_b': diff,
                         'relative_to_b': diff / by[b][f'{k}_mean'], 'larger_seed_range': thr,
                         'real_difference': bool(abs(diff) > thr)})
    pd.DataFrame(comp).to_csv(OUT / f'{PREFIX}_comparisons.csv', index=False)
    for name in ('data', 'seeds', 'summary', 'comparisons'):
        print('wrote', OUT / f'{PREFIX}_{name}.csv')


if __name__ == '__main__':
    main()
