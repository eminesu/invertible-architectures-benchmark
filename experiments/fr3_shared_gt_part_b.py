"""Part B, stage 1 tables and figures of the FR3 shared-ground-truth task: training length of FMPE a=1 3M
on fr3_6d under the cosine schedule (docs/reports/*_fr3-shared-ground-truth-convergence-seeds.md).

Reads the run folders and the results written by experiments/run_fr3_partb.sh. Writes
    metrics/analysis/fr3_shared_ground_truth_convergence_seeds_table{7,8,9}_*.csv
    experiments/figures/fmpe/learning_curves/partb_learning_curves_fmpe_fr3_6d{,_e50-<max>}{,_linear}.{png,svg}
    experiments/figures/fmpe/posterior/partb_posterior_fmpe_fr3_6d_e<chosen>.{png,svg}   (--chosen, not 50)
Figures are never overwritten. Only the posterior figure samples (GPU or CPU, Euler x 64, seed 0).

    .venv/Scripts/python.exe experiments/fr3_shared_gt_part_b.py                     # tables 7, 8 + curves
    .venv/Scripts/python.exe experiments/fr3_shared_gt_part_b.py --chosen 100        # + table 9, posterior
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.plot_analysis import loglog_slope  # noqa: E402

RES = ROOT / 'metrics' / 'results'
RUNS = ROOT / 'experiments' / 'runs'
OUT = ROOT / 'metrics' / 'analysis'
FIGS = ROOT / 'experiments' / 'figures' / 'fmpe'
PREFIX = 'fr3_shared_ground_truth_convergence_seeds'
TITLE = 'FMPE α = 1 3M, fr3_6d'
CLEAR_POST, CLEAR_POS = 0.05, 0.10

LENGTHS = {  # epochs: run folder, val result (eval seed 0), test result
    50: ('fr3_6d_fmpe_s0', 'fr3_6d_fr3_6d_fmpe_s0_partb_eulerx64_val', 'fr3_6d_fr3_6d_fmpe_s0_gtcheck_eulerx64'),
    75: ('fr3_6d_fmpe_e75_s0', 'fr3_6d_fr3_6d_fmpe_e75_s0_eulerx64_val', 'fr3_6d_fr3_6d_fmpe_e75_s0_eulerx64'),
    100: ('fr3_6d_fmpe_e100_s0', 'fr3_6d_fr3_6d_fmpe_e100_s0_eulerx64_val', 'fr3_6d_fr3_6d_fmpe_e100_s0_eulerx64'),
    150: ('fr3_6d_fmpe_e150_s0', 'fr3_6d_fr3_6d_fmpe_e150_s0_eulerx64_val', 'fr3_6d_fr3_6d_fmpe_e150_s0_eulerx64'),
    200: ('fr3_6d_fmpe_e200_s0', 'fr3_6d_fr3_6d_fmpe_e200_s0_eulerx64_val', 'fr3_6d_fr3_6d_fmpe_e200_s0_eulerx64'),
    300: ('fr3_6d_fmpe_e300_s0', 'fr3_6d_fr3_6d_fmpe_e300_s0_eulerx64_val', 'fr3_6d_fr3_6d_fmpe_e300_s0_eulerx64'),
}
LABEL = {50: '50 epochs (committed)', 75: '75 epochs', 100: '100 epochs', 150: '150 epochs', 200: '200 epochs', 300: '300 epochs'}
COLOR = {50: '#257de0', 75: '#f47230', 100: '#00b894', 150: '#f2a600', 200: '#ee7fac', 300: '#008a17'}  # categorical slots 1-6
STYLE = {50: '-', 75: '--', 100: ':', 150: '-.', 200: (0, (6, 2, 1, 2, 1, 2)), 300: (0, (10, 3))}
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'legend.fontsize': 10})


def load(name):
    p = RES / f'{name}.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def flat(r):
    return {
        'err_post_mean': r['err_post']['mean'], 'err_post_median': r['err_post']['median'],
        'err_resim_mean': r['err_resim']['mean'],
        'pos_err_mm_median': r['pos_err_mm']['median'], 'pos_err_mm_p95': r['pos_err_mm']['p95'],
        'rot_err_deg_median': r['rot_err_deg']['median'], 'rot_err_deg_p95': r['rot_err_deg']['p95'],
        'success_1mm_1deg': r['success_rate']['1mm_1deg'], 'success_10mm_5deg': r['success_rate']['10mm_5deg'],
        'joint_limit_violation': r['joint_limit_violation_fraction'], 'coverage_median': r['coverage']['median'],
        'redrawn_samples': r.get('n_redrawn_nonfinite'), 'gt_sha256': r.get('gt_sha256'),
    }


METRICS = ['err_post_mean', 'err_post_median', 'err_resim_mean', 'pos_err_mm_median', 'pos_err_mm_p95',
           'rot_err_deg_median', 'rot_err_deg_p95', 'success_1mm_1deg', 'success_10mm_5deg',
           'joint_limit_violation', 'coverage_median']


def write_csv(name, rows):
    path = OUT / f'{PREFIX}_{name}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
    print('wrote', path.relative_to(ROOT))


def verdict(new, old, noise):
    """Part B rule, new (longer) vs old (shorter) on validation."""
    d_post = (new['err_post_mean'] - old['err_post_mean']) / old['err_post_mean']
    d_pos = (new['pos_err_mm_median'] - old['pos_err_mm_median']) / old['pos_err_mm_median']
    better_post = old['err_post_mean'] - new['err_post_mean'] > noise['err_post_mean']
    better_pos = old['pos_err_mm_median'] - new['pos_err_mm_median'] > noise['pos_err_mm_median']
    if (d_post <= -CLEAR_POST and d_pos >= CLEAR_POS) or (d_pos <= -CLEAR_POS and d_post >= CLEAR_POST):
        return 'mixed', d_post, d_pos
    if (d_post <= -CLEAR_POST or d_pos <= -CLEAR_POS) and d_post < CLEAR_POST and d_pos < CLEAR_POS:
        return 'clear gain', d_post, d_pos
    if better_post or better_pos:
        return 'better beyond noise, below 5% / 10%', d_post, d_pos
    return 'not better beyond noise', d_post, d_pos


def tables():
    a = flat(load('fr3_6d_fr3_6d_fmpe_s0_partb_eulerx64_val'))
    b = flat(load('fr3_6d_fr3_6d_fmpe_s0_partb_evalseed1_eulerx64_val'))
    noise = {k: abs(b[k] - a[k]) for k in METRICS}
    t7 = [{'row': '50 epochs, eval seed 0', **a}, {'row': '50 epochs, eval seed 1', **b},
          {'row': '|seed 1 - seed 0|', **noise},
          {'row': '|seed 1 - seed 0| / seed 0', **{k: noise[k] / a[k] for k in METRICS}}]
    write_csv('table7_validation_noise', t7)

    t8, prev = [], None
    for ep, (run, val, _) in LENGTHS.items():
        r = load(val)
        if r is None:
            continue
        s = json.loads((RUNS / run / 'summary.json').read_text(encoding='utf-8'))
        log = pd.read_csv(RUNS / run / 'log.csv')
        epochs = np.arange(1, len(log) + 1)
        first = int(round(0.6 * ep))
        row = {'epochs': ep, 'run': run, 'result': val, 'train_seconds': s['train_seconds'],
               'final_train_loss': s['train_loss'], 'final_val_loss': s['val_loss'],
               'val_minus_train_gap': s['val_loss'] - s['train_loss'],
               'best_epoch': int(log.val_loss.idxmin()) + 1,
               'val_loss_loglog_slope_last40pct': loglog_slope(epochs, log.val_loss.to_numpy(), first, ep),
               'slope_epochs': f'{first}-{ep}', **flat(r)}
        if prev is not None:
            for k in METRICS:
                row[f'{k}_rel_vs_prev'] = (row[k] - prev[k]) / prev[k]
            row['compared_with'] = prev['epochs']
            row['verdict'] = verdict(row, prev, noise)[0]
        # overfitting: lowest val loss not at the last epoch, or worse on validation than any shorter run
        flags = []
        if row['best_epoch'] != ep:
            flags.append(f"lowest val loss at epoch {row['best_epoch']}, not {ep}")
        for r in t8:
            worse = [k for k in ('err_post_mean', 'pos_err_mm_median', 'final_val_loss') if row[k] > r[k]]
            if worse:
                flags.append(f"worse than {r['epochs']} epochs on {', '.join(worse)}")
        row['overfitting_flag'] = '; '.join(flags) or 'none'
        t8.append(row)
        prev = row
    by_ep = {r['epochs']: r for r in t8}
    for new, old in ((100, 50), (200, 100), (300, 200)):  # longer-range comparisons as well
        if new in by_ep and old in by_ep:
            rn, ro = by_ep[new], by_ep[old]
            t8.append({'epochs': f'{new} vs {old}', 'compared_with': old, 'verdict': verdict(rn, ro, noise)[0],
                       **{f'{k}_rel_vs_prev': (rn[k] - ro[k]) / ro[k] for k in METRICS}})
    write_csv('table8_lengths_validation', t8)
    for r in t8:
        print({k: (f'{v:.5g}' if isinstance(v, float) else v) for k, v in r.items()
               if k in ('epochs', 'train_seconds', 'final_val_loss', 'best_epoch', 'val_loss_loglog_slope_last40pct',
                        'err_post_mean', 'pos_err_mm_median', 'err_post_mean_rel_vs_prev',
                        'pos_err_mm_median_rel_vs_prev', 'verdict', 'redrawn_samples')})
    print('noise', {k: f'{noise[k] / a[k]:.2%}' for k in METRICS})


def table9(chosen):
    rows = []
    for ep in sorted({50, 100, 200, chosen}):
        run, _, test = LENGTHS[ep]
        r = load(test)
        if r is None:
            continue
        rows.append({'epochs': ep, 'run': run, 'result': test, **flat(r),
                     'inference_seconds': r['inference_seconds']})
    for r in rows[1:]:
        rows.append({'epochs': f"{r['epochs']} vs 50", **{f'{k}_rel': (r[k] - rows[0][k]) / rows[0][k] for k in METRICS}})
    write_csv('table9_chosen_length_test', rows)
    for r in rows:
        print({k: (f'{v:.5g}' if isinstance(v, float) else v) for k, v in r.items() if k != 'gt_sha256'})


def save(fig, path):
    if path.with_suffix('.png').exists() or path.with_suffix('.svg').exists():
        raise SystemExit(f'{path}.png/.svg exists already; not overwriting')
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=150)
    plt.close(fig)
    print('wrote', path.relative_to(ROOT))


def curves():
    logs = {ep: pd.read_csv(RUNS / run / 'log.csv') for ep, (run, _, _) in LENGTHS.items()
            if (RUNS / run / 'log.csv').exists()}
    lo = min(min(l.val_loss.min(), l.train_loss.min()) for l in logs.values())
    hi = max(max(l.val_loss.max(), l.train_loss.max()) for l in logs.values())
    # the 50-100 figures are committed; a figure with more lengths gets its own name
    suffix = '' if max(logs) <= 100 else f'_e50-{max(logs)}'
    sub = f'{TITLE}, training seed 0, cosine schedule; validation set = 20,000 held-out samples'

    def panel(ax, ep, l, col, loglog):
        x = l.epoch + 1
        ax.plot(x, l[col], color=COLOR[ep], ls=STYLE[ep], lw=2, label=LABEL[ep])
        ax.plot(x.iloc[-1], l[col].iloc[-1], 'o', color=COLOR[ep], ms=7, mec='white', mew=1.2)
        if loglog:
            ax.set_xscale('log'); ax.set_yscale('log')

    def finish(ax, title):
        ax.set_title(title, loc='left')
        ax.grid(True, which='both', color='0.9', lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    def legend(ax):
        h, lab = ax.get_legend_handles_labels()
        h.append(plt.Line2D([], [], ls='none', marker='o', color='0.3', ms=7)); lab.append("each run's last epoch")
        ax.legend(h, lab, frameon=False)

    fig, ax = plt.subplots(3, 1, figsize=(8, 11), sharex=True, gridspec_kw={'height_ratios': [3, 3, 2]})
    for ep, l in logs.items():
        panel(ax[0], ep, l, 'val_loss', True)
        panel(ax[1], ep, l, 'train_loss', True)
        panel(ax[2], ep, l, 'lr', False)
        ax[2].set_xscale('log')
    for a in ax[:2]:
        a.set_ylim(lo * 0.97, hi * 1.03)
    ax[0].set_ylabel('validation flow-matching loss\n(velocity regression error, log scale)')
    ax[1].set_ylabel('training flow-matching loss\n(epoch mean, log scale)')
    ax[2].set_ylabel('learning rate\n(end of epoch)')
    ax[2].set_ylim(0, 1.1e-3)
    ax[2].set_xlabel('epoch (log scale)')
    finish(ax[0], '(a) validation loss, every training length')
    finish(ax[1], '(b) training loss, every training length')
    finish(ax[2], '(c) cosine learning rate: each length decays to zero at its own last epoch')
    legend(ax[0])
    fig.suptitle(f'Training length under the cosine schedule\n{sub}', fontsize=11)
    fig.tight_layout()
    save(fig, FIGS / 'learning_curves' / f'partb_learning_curves_fmpe_fr3_6d{suffix}')

    fig, ax = plt.subplots(2, 1, figsize=(8, 8.5), sharex=True)
    for ep, l in logs.items():
        panel(ax[0], ep, l, 'val_loss', False)
        panel(ax[1], ep, l, 'train_loss', False)
    for a in ax:
        a.set_ylim(lo * 0.97, min(hi, 4.6))
    ax[0].set_ylabel('validation flow-matching loss\n(velocity regression error)')
    ax[1].set_ylabel('training flow-matching loss\n(epoch mean)')
    ax[1].set_xlabel('epoch')
    finish(ax[0], '(a) validation loss, linear axes (y cut at 4.6; epochs 1-2 above)')
    finish(ax[1], '(b) training loss, linear axes, same y range')
    legend(ax[0])
    fig.suptitle(f'Training length under the cosine schedule (linear axes)\n{sub}', fontsize=11)
    fig.tight_layout()
    save(fig, FIGS / 'learning_curves' / f'partb_learning_curves_fmpe_fr3_6d{suffix}_linear')


def posterior(chosen, device, index=(0, 1, 2)):
    import torch
    from experiments.evaluate_fmpe import load_run
    from metrics.benchmarks import load_test_conditions
    from metrics.ground_truth import ground_truth_posterior
    from robot_ik.kinematics import joint_limits
    lo_lim, hi_lim = (np.asarray(a, dtype=np.float64) for a in joint_limits())
    y_star, _ = load_test_conditions('fr3_6d')
    gt = ground_truth_posterior('fr3_6d', y_star, verbose=False)
    samples, per_pose = {}, {}
    for ep in (50, chosen):
        run, _, test = LENGTHS[ep]
        model, _ = load_run(run, device)
        torch.manual_seed(0)
        with torch.no_grad():
            samples[ep] = model.sample(y_star[list(index)], 1000, steps=64, method='euler').cpu().numpy().astype(np.float64)
        with np.load(RES / f'{test}.npz') as f:
            per_pose[ep] = (f['err_post'][list(index)], f['pos_err_mm_median'][list(index)])
        n_bad = int((~np.isfinite(samples[ep])).any(-1).sum())
        print(f'{ep} epochs: non-finite samples in the figure {n_bad}')

    fig = plt.figure(figsize=(22, 4.3 * len(index) + 1.6), layout='constrained')
    subs = fig.subfigures(len(index) + 1, 1, height_ratios=[4.3] * len(index) + [0.7])
    handles = None
    for r, (sf, i) in enumerate(zip(subs, index)):
        row = sf.subplots(1, 7)
        e50, p50 = per_pose[50][0][r], per_pose[50][1][r]
        ec, pc = per_pose[chosen][0][r], per_pose[chosen][1][r]
        sf.suptitle(f'test pose #{i}:   50 epochs: Err_post {e50:.4f}, median position error {p50:.2f} mm   |   '
                    f'{chosen} epochs: Err_post {ec:.4f}, median position error {pc:.2f} mm',
                    fontsize=12, fontweight='bold')
        for d, ax in enumerate(row):
            x = [samples[ep][r][:, d] for ep in (50, chosen)]
            x = [v[np.isfinite(v)] for v in x]
            lo, hi = np.quantile(np.concatenate(x + [gt[i][:, d]]), [0.002, 0.998])
            lo, hi = min(lo, lo_lim[d]), max(hi, hi_lim[d])
            pad = 0.03 * (hi - lo)
            bins = np.linspace(lo - pad, hi + pad, 50)
            ax.hist(gt[i][:, d], bins, density=True, color='0.75', label='ground truth (exact posterior, 1000 samples)')
            for ep, v in zip((50, chosen), x):
                ax.hist(v, bins, density=True, histtype='step', color=COLOR[ep], ls=STYLE[ep], lw=1.8,
                        label=f'FMPE, {LABEL[ep]} (1000 samples)')
            for b in (lo_lim[d], hi_lim[d]):
                ax.axvline(b, color='k', ls='--', lw=1)
            ax.set_title(f'joint {d + 1}', fontsize=11)
            ax.set_xlabel('joint angle (rad)')
            if d == 0:
                ax.set_ylabel('density')
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
        if handles is None:
            handles = row[0].get_legend_handles_labels()
    h, lab = handles
    h.append(plt.Line2D([], [], color='k', ls='--', lw=1)); lab.append('joint limits (URDF)')
    subs[-1].legend(h, lab, loc='center', ncol=4, frameon=False, fontsize=12)
    fig.suptitle(f'{TITLE}: posterior joint marginals, 50 vs {chosen} epochs, test split (poses 0, 1, 2), '
                 f'Euler x 64', fontsize=14)
    save(fig, FIGS / 'posterior' / f'partb_posterior_fmpe_fr3_6d_e{chosen}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--chosen', type=int, choices=[50, 75, 100, 150, 200, 300], default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--skip-curves', action='store_true')
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tables()
    if not args.skip_curves:
        curves()
    if args.chosen and args.chosen != 50:
        table9(args.chosen)
        if not (FIGS / 'posterior' / f'partb_posterior_fmpe_fr3_6d_e{args.chosen}.png').exists():
            posterior(args.chosen, args.device)


if __name__ == '__main__':
    main()
