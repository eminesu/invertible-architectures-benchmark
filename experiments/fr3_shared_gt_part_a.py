"""Part A tables of the FR3 shared-ground-truth task (docs/reports/*_fr3-shared-ground-truth-convergence-seeds.md).

Reads only committed / local files and the _gtcheck results written by experiments/run_fr3_gtcheck.sh;
nothing is trained or sampled here. Writes
metrics/analysis/fr3_shared_ground_truth_convergence_seeds_<table>.csv and prints the markdown tables.

    .venv/Scripts/python.exe experiments/fr3_shared_gt_part_a.py
"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'metrics' / 'results'
RUNS = ROOT / 'experiments' / 'runs'
OUT = ROOT / 'metrics' / 'analysis'
PREFIX = 'fr3_shared_ground_truth_convergence_seeds'
TASKS = ['fr3_6d', 'fr3_5d']
TIE = 5e-4

GT_FILES = [  # file, set, expected sha256 (docs/reports/2026-11-11_fr3-fmpe.md)
    ('gt_fr3_6d_n1000_s777_3297457ebd.npz', 'fr3_6d val', '28a1c3cb09ac0a98cae41165ac7a991bba47eb861bd69ce3c205756b9dcefe3b'),
    ('gt_fr3_6d_n1000_s777_fb7720ec0b.npz', 'fr3_6d test', '711109df632d22444df9f80fbe87ac994d71687e44c6b6796eddaa4777c01063'),
    ('gt_fr3_5d_n1000_s777_068e186e5c.npz', 'fr3_5d val', '90a6fa733143b6a1d8da5679857a327beca5bf08ccf8d80f7751bd0fc384182a'),
    ('gt_fr3_5d_n1000_s777_f0b43cd65f.npz', 'fr3_5d test', 'bf60146d296ef6541c2f33224b26f9c6bcebe5604c4e62ef4b207fa99b80ecc8'),
]

# (label, run suffix, committed result name, _gtcheck result name), in the task order
CFMPE_TAG = 'width1-1-1-1-1-1-1_eulerx64'
MODELS = [
    ('FMPE α = 1, 3M', 'fmpe_s0', '{run}_eulerx64', '{run}_gtcheck_eulerx64'),
    ('FMPE α = 0, 3M', 'fmpe_a0_s0', '{run}_eulerx64', '{run}_gtcheck_eulerx64'),
    ('FMPE α = 1, 1M', 'fmpe_p1000000_s0', '{run}_eulerx64', '{run}_gtcheck_eulerx64'),
    ('cFMPE', 'cfmpe_s0', '{run}_' + CFMPE_TAG, '{run}_gtcheck_' + CFMPE_TAG),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def result(task, name):
    path = RES / f'{task}_{name}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def metrics(r):
    return {
        'err_post_mean': r['err_post']['mean'], 'err_post_median': r['err_post']['median'],
        'err_resim_mean': r['err_resim']['mean'], 'pos_err_mm_median': r['pos_err_mm']['median'],
        'success_1mm_1deg': r['success_rate']['1mm_1deg'], 'success_10mm_5deg': r['success_rate']['10mm_5deg'],
    }


POSE = ['pos_err_mm_median', 'success_1mm_1deg', 'success_10mm_5deg']


def sampling_noise():
    """Pose-metric noise from the only committed repeat with another evaluation seed (fr3_6d FMPE a=1 and
    a=0, eval seeds 0 and 1, same model and GT). Threshold = 2 x the larger of the two |seed 0 - seed 1|
    differences; median position error relative to its value."""
    diffs = {k: [] for k in POSE}
    for run in ('fmpe_s0', 'fmpe_a0_s0'):
        a = metrics(result('fr3_6d', f'fr3_6d_{run}_eulerx64'))
        b = metrics(result('fr3_6d', f'fr3_6d_{run}_evalseed1_eulerx64'))
        diffs['pos_err_mm_median'].append(abs(a['pos_err_mm_median'] - b['pos_err_mm_median']) / a['pos_err_mm_median'])
        for k in POSE[1:]:
            diffs[k].append(abs(a[k] - b[k]))
    return {k: 2 * max(v) for k, v in diffs.items()}, diffs


def write_csv(name, rows):
    path = OUT / f'{PREFIX}_{name}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    return path


def md(rows, fmt=None):
    fmt = fmt or {}
    cols = list(rows[0])
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        out.append('| ' + ' | '.join(fmt.get(c, str)(r[c]) if r[c] is not None else '–' for c in cols) + ' |')
    return '\n'.join(out)


def g(v, p=5):
    return f'{v:.{p}g}' if isinstance(v, float) else str(v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. ground-truth files
    t1 = []
    for name, which, expected in GT_FILES:
        path = ROOT / 'metrics' / 'cache' / name
        local = sha256(path) if path.exists() else None
        t1.append({'file': name, 'set': which, 'size_bytes': path.stat().st_size if path.exists() else None,
                   'expected_sha256': expected, 'local_sha256': local, 'match': 'yes' if local == expected else 'NO'})
    write_csv('table1_ground_truth_files', t1)

    # 2. pose files
    t2 = []
    for task in TASKS:
        for split in ('val', 'test'):
            path = ROOT / 'metrics' / 'conditions' / f'{task}{"_val" if split == "val" else ""}.npz'
            with np.load(path) as f:
                n = len(f['y_star'])
            t2.append({'file': f'metrics/conditions/{path.name}', 'set': f'{task} {split}', 'poses': n,
                       'sha256': sha256(path)})
    write_csv('table2_pose_files', t2)

    # 3-4. re-score
    thr, seed_diffs = sampling_noise()
    rescore = {}
    for task in TASKS:
        rows = []
        for label, suffix, committed_name, check_name in MODELS:
            run = f'{task}_{suffix}'
            c, n = result(task, committed_name.format(run=run)), result(task, check_name.format(run=run))
            row = {'model': label, 'run': run, 'sampler': 'Euler x 64' + (' (nominal prior)' if 'cfmpe' in suffix else '')}
            if c is None or n is None:
                row['status'] = 'committed missing' if c is None else '_gtcheck not run'
                rows.append(row)
                continue
            mc, mn = metrics(c), metrics(n)
            for k in mc:
                row[f'{k}_committed'], row[f'{k}_gtcheck'], row[f'{k}_diff'] = mc[k], mn[k], mn[k] - mc[k]
            row['redrawn_committed'] = c.get('n_redrawn_nonfinite')
            row['redrawn_gtcheck'] = n.get('n_redrawn_nonfinite')
            row['gt_sha256_gtcheck'] = n.get('gt_sha256')
            post_ok = abs(row['err_post_mean_diff']) < TIE
            pose_ok = (abs(row['pos_err_mm_median_diff']) / mc['pos_err_mm_median'] <= thr['pos_err_mm_median']
                       and all(abs(row[f'{k}_diff']) <= thr[k] for k in POSE[1:]))
            row['verdict'] = 'confirmed' if post_ok and pose_ok else 'changed'
            row['status'] = 'scored'
            rows.append(row)
        rescore[task] = rows
        write_csv(f'table{3 if task == "fr3_6d" else 4}_rescore_{task}', rows)

    # 5. training data
    t5 = []
    for task in TASKS:
        for label, suffix, _, _ in MODELS:
            cfg = json.loads((RUNS / f'{task}_{suffix}' / 'config.json').read_text(encoding='utf-8'))
            if 'data_seeds' in cfg:
                tr, va, src = cfg['data_seeds'][0], cfg['data_seeds'][1], 'config.json data_seeds'
            else:  # train_fmpe.py: make_dataset(seed=10_000 + seed) / (20_000 + seed), not written to config
                tr, va, src = 10_000 + cfg['seed'], 20_000 + cfg['seed'], 'train_fmpe.py: 10000/20000 + seed'
            notes = []
            if cfg.get('prior_mode') == 'family':
                notes.append(f"width-conditioned prior family, widths in {cfg['prior_range']}, nominal fraction "
                             f"{cfg['nominal_fraction']} (audited: 25.07% nominal rows)")
            if cfg.get('gpu'):
                notes.append(f"trained on {cfg['gpu']}")
            t5.append({'model': label, 'run': f'{task}_{suffix}', 'n_train': cfg['n_train'], 'n_val': cfg['n_val'],
                       'model_seed': cfg['seed'], 'train_data_seed': tr, 'val_data_seed': va, 'seed_source': src,
                       'alpha': cfg['alpha'], 'n_params': cfg['n_params'], 'epochs': cfg['epochs'],
                       'batch_size': cfg['batch_size'], 'notes': '; '.join(notes)})
    write_csv('table5_training_data', t5)

    # 6. training-length evidence
    ll = pd.read_csv(OUT / 'fr3_loglog.csv')
    t6 = []
    for task in TASKS:
        for label, suffix, _, _ in MODELS:
            run = f'{task}_{suffix}'
            r = ll[(ll.run == run) & (ll.series == 'val_loss')].iloc[0]
            log = pd.read_csv(RUNS / run / 'log.csv')  # epochs 0-49 -> 1-50
            val = {e: float(log.loc[log.epoch == e - 1, 'val_loss'].iloc[0]) for e in (25, 40, 50)}
            t6.append({'model': label, 'run': run, 'slope_30_50': float(r.slope_30_50),
                       'last10_share': float(r.late_drop_share), 'val_loss_e25': val[25], 'val_loss_e40': val[40],
                       'val_loss_e50': val[50], 'best_epoch': int(r.best_epoch)})
    write_csv('table6_training_length_evidence', t6)

    print('## sampling-noise thresholds', {k: g(v) for k, v in thr.items()}, 'from', {k: [g(x) for x in v] for k, v in seed_diffs.items()})
    print(md(t1)); print(); print(md(t2)); print()
    for task in TASKS:
        print(f'### {task}')
        for r in rescore[task]:
            print({k: g(v) for k, v in r.items()})
    print(); print(md(t5)); print(); print(md(t6, {k: (lambda v: f'{v:.4f}') for k in ('slope_30_50', 'val_loss_e25', 'val_loss_e40', 'val_loss_e50')} | {'last10_share': lambda v: f'{100 * v:.2f}%'}))


if __name__ == '__main__':
    main()
