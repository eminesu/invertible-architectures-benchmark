"""Tables, verdicts and figures of FR3 Part D (more capacity: FMPE alpha = 1 and cFMPE at 10M parameters,
300 epochs), from metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partd_{timing,timing_cfmpe,
<task>,cfmpe_<task>}.json (experiments/check_fr3_partd_timing.py, experiments/run_fr3_partd.py) and the Part C
pair files (1M and 3M, three seeds). Nothing is trained or evaluated here; the 1M and 3M runs are only read.

    .venv/Scripts/python.exe experiments/fr3_partd_report.py              # tables and verdicts
    .venv/Scripts/python.exe experiments/fr3_partd_report.py --figures    # + figures (never overwritten)

Writes metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partd_{timing,capacity,verdict,methods}.csv,
experiments/figures/fmpe/model_size/partd_size_trend_e300.{png,svg} and
experiments/figures/fmpe/learning_curves/partd_learning_curves_<task>_<method>_3m_vs_10m.{png,svg}.

Verdict, 10M (one seed) vs the same method's 3M three-seed mean on test, checked in this order:
  overfitting   - the 10M's lowest val loss is not at the last epoch beyond 1e-4, or the 10M is worse than
                  the 3M by more than the 3M's seed range on Err_post or on median position error;
  clear gain    - Err_post down >= 5% or median position error down >= 10%, neither worse by more than that,
                  and the qualifying difference larger than the 3M's seed range;
  inconclusive  - neither, but the 10M's validation loss falls faster at the end (log-log slope over the last
                  40% of epochs steeper than the 3M seed 0's): "10M may need longer training";
  no clear gain - anything else.
FMPE and cFMPE losses are never compared (cFMPE's are over its prior family); the methods are compared on
test metrics only.
"""

import argparse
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
from experiments.run_fr3_partb_stage2 import GT_TEST, VAL_TOL, flat, load, result_name  # noqa: E402

RUNS = ROOT / 'experiments' / 'runs'
OUT = ROOT / 'metrics' / 'analysis'
FIGS = ROOT / 'experiments' / 'figures' / 'fmpe'
P = 'fr3_shared_ground_truth_convergence_seeds'
TASKS = ('fr3_6d', 'fr3_5d')
PAIRS = {('fmpe', 'fr3_6d'): {'1M': 7, '3M': 1}, ('fmpe', 'fr3_5d'): {'1M': 8, '3M': 2},
         ('cfmpe', 'fr3_6d'): {'3M': 5}, ('cfmpe', 'fr3_5d'): {'3M': 6}}  # Part C pairs
NAME = {'fmpe': 'FMPE α = 1', 'cfmpe': 'cFMPE'}
METRICS = ['err_post_mean', 'err_post_median', 'err_resim_mean', 'pos_err_mm_median', 'pos_err_mm_p95',
           'rot_err_deg_median', 'rot_err_deg_p95', 'success_1mm_1deg', 'success_10mm_5deg',
           'joint_limit_violation', 'coverage_median', 'redrawn_samples']
TRAIN = ['train_seconds', 'final_train_loss', 'final_val_loss', 'gap_val_minus_train']
TAIL = 0.4  # last 40% of epochs for the log-log slope
COLOR = {('fmpe', 'fr3_6d'): '#257de0', ('fmpe', 'fr3_5d'): '#f47230',
         ('cfmpe', 'fr3_6d'): '#00b894', ('cfmpe', 'fr3_5d'): '#ee7fac'}
MARK = {('fmpe', 'fr3_6d'): 'o', ('fmpe', 'fr3_5d'): 's', ('cfmpe', 'fr3_6d'): 'D', ('cfmpe', 'fr3_5d'): '^'}
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'legend.fontsize': 9.5})


def jload(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def slope(run, epochs=300):
    log = pd.read_csv(RUNS / run / 'log.csv')
    e = log.epoch.to_numpy() + 1
    m = e > (1 - TAIL) * epochs
    return float(np.polyfit(np.log(e[m]), np.log(log.val_loss.to_numpy()[m]), 1)[0])


def ten_path(kind, task):
    return OUT / (f'{P}_partd_' + ('' if kind == 'fmpe' else 'cfmpe_') + f'{task}.json')


def group_row(kind, task, size, seeds):
    run0 = seeds[0]['run']
    cfg = jload(RUNS / run0 / 'config.json')
    row = {'method': kind, 'task': task, 'model': f'{NAME[kind]} {size}', 'size': size, 'n_seeds': len(seeds),
           'n_params': cfg['n_params'], 'width': cfg['hidden_resolved'], 'runs': ', '.join(s['run'] for s in seeds),
           'best_epochs': ', '.join(str(s['best_epoch']) for s in seeds),
           'flags': ' | '.join(f"seed {s['seed']}: {'; '.join(s['flags'])}" for s in seeds if s['flags'])}
    for k in TRAIN + METRICS:
        v = np.array([s[k] for s in seeds], float)
        row[f'{k}_mean'], row[f'{k}_std'] = v.mean(), v.std(ddof=1)
        row[f'{k}_min'], row[f'{k}_max'] = v.min(), v.max()
    row['err_post_range'] = row['err_post_mean_max'] - row['err_post_mean_min']
    row['pos_err_mm_median_range'] = row['pos_err_mm_median_max'] - row['pos_err_mm_median_min']
    v = load(result_name(task, kind, run0, 'val'))
    v = flat(v) if v else None
    row.update(val_seed=0, val_err_post_mean=v['err_post_mean'] if v else np.nan,
               val_pos_err_mm_median=v['pos_err_mm_median'] if v else np.nan, val_slope_last40=slope(run0))
    return row


def ten_row(kind, task, d):
    row = {'method': kind, 'task': task, 'model': f'{NAME[kind]} 10M', 'size': '10M', 'n_seeds': 1,
           'n_params': d['n_params'], 'width': d['width'], 'runs': d['run'], 'best_epochs': str(d['best_epoch']),
           'flags': '; '.join(d['flags'])}
    for k in TRAIN:
        row[f'{k}_mean'] = d[k]
    for k in METRICS:
        row[f'{k}_mean'] = d['test'][k]
    row.update(val_seed=0, val_err_post_mean=d['val']['err_post_mean'],
               val_pos_err_mm_median=d['val']['pos_err_mm_median'], val_slope_last40=slope(d['run']),
               data_identical_to_3m_seed0=d['data_identical_to_3m_seed0'],
               config_diff_vs_3m_seed0=json.dumps(d['config_diff_vs_3m_seed0'], default=str),
               unexpected_config_diff=json.dumps(d['unexpected_config_diff'], default=str))
    return row


def verdict(kind, d, ref):
    """d: the 10M state; ref: the same method's 3M group row."""
    t = d['test']
    diff_ep = t['err_post_mean'] - ref['err_post_mean_mean']
    diff_pos = t['pos_err_mm_median'] - ref['pos_err_mm_median_mean']
    rel_ep, rel_pos = diff_ep / ref['err_post_mean_mean'], diff_pos / ref['pos_err_mm_median_mean']
    r_ep, r_pos = ref['err_post_range'], ref['pos_err_mm_median_range']
    s10, s3 = slope(d['run']), ref['val_slope_last40']
    out = {'method': kind, 'task': d['task'], 'err_post_10m': t['err_post_mean'],
           'err_post_3m_mean': ref['err_post_mean_mean'], 'err_post_diff': diff_ep, 'err_post_rel': rel_ep,
           'err_post_3m_seed_range': r_ep, 'err_post_beyond_range': bool(abs(diff_ep) > r_ep),
           'pos_10m': t['pos_err_mm_median'], 'pos_3m_mean': ref['pos_err_mm_median_mean'], 'pos_diff': diff_pos,
           'pos_rel': rel_pos, 'pos_3m_seed_range': r_pos, 'pos_beyond_range': bool(abs(diff_pos) > r_pos),
           'val_slope_last40_10m': s10, 'val_slope_last40_3m_seed0': s3, 'best_epoch_10m': d['best_epoch'],
           'last_minus_lowest_val_10m': d['last_minus_lowest_val'], 'flags_10m': '; '.join(d['flags'])}
    late = d['best_epoch'] != d['epochs'] and d['last_minus_lowest_val'] > VAL_TOL
    metrics = (('Err_post', diff_ep, rel_ep, r_ep, -0.05), ('median position error', diff_pos, rel_pos, r_pos, -0.10))
    worse = [m for m, df, rel, r, lim in metrics if df > r]
    gain = [m for m, df, rel, r, lim in metrics if rel <= lim and abs(df) > r]
    if late or worse:
        why = ([f"lowest val loss at epoch {d['best_epoch']}, {d['last_minus_lowest_val']:.2e} above it at the "
                f"last epoch"] if late else []) + [f'10M worse than 3M beyond the seed range on {m}' for m in worse]
        out.update(verdict='overfitting', reason='; '.join(why))
    elif gain and rel_ep <= 0.05 and rel_pos <= 0.10:
        out.update(verdict='clear gain', reason='down beyond the 3M seed range on ' + ' and '.join(gain))
    elif s10 < s3:
        out.update(verdict='inconclusive: 10M may need longer training',
                   reason=f'validation-loss slope over the last 40% of epochs {s10:.4f} (10M) vs {s3:.4f} (3M seed 0)')
    else:
        better = [m for m, df, rel, r, lim in metrics if df < -r]
        out.update(verdict='no clear gain',
                   reason=('better beyond the 3M seed range on ' + ' and '.join(better)) if better
                   else 'not better beyond the 3M seed range')
    return out


def methods_rows(groups, tens):
    """FMPE alpha = 1 vs cFMPE on test, at 3M (three-seed means) and at 10M (seed 0), per task."""
    rows = []
    for task in TASKS:
        for size in ('3M', '10M'):
            if size == '3M':
                f, c = groups[('fmpe', task, '3M')], groups[('cfmpe', task, '3M')]
                fv = {k: f[f'{k}_mean'] for k in METRICS}
                cv = {k: c[f'{k}_mean'] for k in METRICS}
            else:
                if ('fmpe', task) not in tens or ('cfmpe', task) not in tens:
                    continue
                fv, cv = tens[('fmpe', task)]['test'], tens[('cfmpe', task)]['test']
            for k in ('err_post_mean', 'pos_err_mm_median'):
                rows.append({'task': task, 'size': size, 'metric': k, 'fmpe': fv[k], 'cfmpe': cv[k],
                             'fmpe_minus_cfmpe': fv[k] - cv[k], 'relative_to_cfmpe': (fv[k] - cv[k]) / cv[k],
                             'fmpe_ahead': bool(fv[k] < cv[k])})
    return rows


def save(fig, path):
    if path.with_suffix('.png').exists() or path.with_suffix('.svg').exists():
        print(f'{path.name} exists already; not overwriting')
        plt.close(fig)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(path.with_suffix(f'.{ext}'), dpi=150)
    plt.close(fig)
    print('wrote', path.relative_to(ROOT))


def size_figure(groups, tens):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, k, lab in ((axes[0], 'err_post_mean', 'test Err_post, mean over 1000 poses\n(MMD², log scale)'),
                       (axes[1], 'pos_err_mm_median', 'test median position error\n(mm, log scale)')):
        for task in TASKS:
            # committed FMPE 50-epoch trend (300k / 1M / 3M, seed 0), scored on the verified ground truth
            xs, ys = [], []
            for run in (f'{task}_fmpe_p300000_s0_gtcheck', f'{task}_fmpe_p1000000_s0_gtcheck', f'{task}_fmpe_s0_gtcheck'):
                r = load(result_name(task, 'fmpe', run, 'test'))
                assert r and r['gt_sha256'] == GT_TEST[task], run
                xs.append(r['n_params']); ys.append(flat(r)[k])
            ax.plot(xs, ys, color='0.6', ls='--', lw=1.6, marker=MARK[('fmpe', task)], ms=6, mfc='white', mec='0.5')
        for (kind, task), pairs in PAIRS.items():
            c, mk = COLOR[(kind, task)], MARK[(kind, task)]
            g = [groups[(kind, task, s)] for s in pairs]
            x = [r['n_params'] for r in g]
            y = [r[f'{k}_mean'] for r in g]
            lo = [r[f'{k}_mean'] - r[f'{k}_min'] for r in g]
            hi = [r[f'{k}_max'] - r[f'{k}_mean'] for r in g]
            if (kind, task) in tens:
                d = tens[(kind, task)]
                ax.plot([x[-1], d['n_params']], [y[-1], d['test'][k]], color=c, lw=2, ls=':')
                ax.plot(d['n_params'], d['test'][k], marker='*', ms=17, color=c, mec='black', mew=0.8, ls='none')
                ax.annotate('1 seed', (d['n_params'], d['test'][k]), textcoords='offset points', xytext=(9, -4),
                            fontsize=9, color='0.25')
            ax.errorbar(x, y, yerr=[lo, hi], color=c, lw=2, marker=mk, ms=7, capsize=4, mec='white')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('trainable parameters (log scale)')
        ax.set_ylabel(lab)
        ax.grid(True, which='both', color='0.9', lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_title('(a) test Err_post against model size', loc='left')
    axes[1].set_title('(b) test median position error against model size', loc='left')
    h = []
    for (kind, task), pairs in PAIRS.items():
        sizes = ' and '.join(pairs)
        h.append(plt.Line2D([], [], color=COLOR[(kind, task)], marker=MARK[(kind, task)], lw=2,
                            label=f'{NAME[kind]}, {task}, 300 epochs: {sizes}, mean of 3 seeds (bars: min–max)'))
    h.append(plt.Line2D([], [], color='0.3', marker='*', ms=13, ls=':', mec='black',
                        label='10M, 300 epochs, 1 seed (seed 0), in the colour of its model and task'))
    for task in TASKS:
        h.append(plt.Line2D([], [], color='0.6', ls='--', marker=MARK[('fmpe', task)], mfc='white', mec='0.5',
                            label=f'FMPE α = 1, {task}, 50 epochs (committed runs, seed 0): 300k / 1M / 3M'))
    fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    missing = [f'{NAME[k]} {t}' for k, t in PAIRS if (k, t) not in tens]
    note = f'\n10M not trained for: {", ".join(missing)}' if missing else ''
    fig.suptitle('FMPE α = 1 and cFMPE (nominal prior), model size at 300 epochs, fr3_6d and fr3_5d, test split '
                 f'(1000 poses), Euler × 64{note}', fontsize=11)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    save(fig, FIGS / 'model_size' / 'partd_size_trend_e300')


def curves(kind, task, d, ref_run):
    a3, a10 = '3M (seed 0)', '10M (seed 0)'
    logs = {a3: pd.read_csv(RUNS / ref_run / 'log.csv'), a10: pd.read_csv(RUNS / d['run'] / 'log.csv')}
    color = {a3: '#257de0', a10: '#f47230'}
    style = {a3: '-', a10: (0, (10, 3))}
    lo = min(min(l.val_loss.min(), l.train_loss.min()) for l in logs.values())
    hi = max(max(l.val_loss.max(), l.train_loss.max()) for l in logs.values())
    fig, ax = plt.subplots(3, 1, figsize=(8, 11), sharex=True, gridspec_kw={'height_ratios': [3, 3, 2]})
    ax[0].axvspan((1 - TAIL) * 300, 300, color='0.93', zorder=0, label='last 40% of epochs (slope window)')
    for name, l in logs.items():
        x = l.epoch + 1
        for a, col in zip(ax, ('val_loss', 'train_loss', 'lr')):
            a.plot(x, l[col], color=color[name], ls=style[name], lw=2, label=name)
            a.plot(x.iloc[-1], l[col].iloc[-1], 'o', color=color[name], ms=7, mec='white', mew=1.2)
    for a in ax[:2]:
        a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(lo * 0.97, hi * 1.03)
    ax[2].set_xscale('log'); ax[2].set_ylim(0, 1.1e-3)
    ax[0].set_ylabel('validation flow-matching loss\n(velocity regression error, log scale)')
    ax[1].set_ylabel('training flow-matching loss\n(epoch mean, log scale)')
    ax[2].set_ylabel('learning rate\n(end of epoch)')
    ax[2].set_xlabel('epoch (log scale)')
    for a, t in zip(ax, ('(a) validation loss', '(b) training loss',
                         '(c) cosine learning rate: both decay to zero at epoch 300')):
        a.set_title(t, loc='left')
        a.grid(True, which='both', color='0.9', lw=0.6)
        for side in ('top', 'right'):
            a.spines[side].set_visible(False)
    h, lab = ax[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls='none', marker='o', color='0.3', ms=7)); lab.append("each run's last epoch")
    ax[0].legend(h, lab, frameon=False)
    note = '\n(cFMPE: loss over its prior family, not comparable with FMPE losses)' if kind == 'cfmpe' else ''
    fig.suptitle(f'{NAME[kind]}, 3M vs 10M parameters, {task}, 300 epochs, training seed 0, same training data;\n'
                 f'validation set = 20,000 held-out samples{note}', fontsize=11)
    fig.tight_layout()
    save(fig, FIGS / 'learning_curves' / f'partd_learning_curves_{task}_{kind}_3m_vs_10m')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--figures', action='store_true')
    args = ap.parse_args()
    timing = [{'method': 'fmpe', **jload(OUT / f'{P}_partd_timing.json')}]
    if (OUT / f'{P}_partd_timing_cfmpe.json').exists():
        timing.append(jload(OUT / f'{P}_partd_timing_cfmpe.json'))
    pd.DataFrame(timing).to_csv(OUT / f'{P}_partd_timing.csv', index=False)
    groups, tens, rows, verdicts = {}, {}, [], []
    for (kind, task), pairs in PAIRS.items():
        for size, pair in pairs.items():
            groups[(kind, task, size)] = group_row(kind, task, size, jload(OUT / f'{P}_partc_pair{pair}.json')['seeds'])
            rows.append(groups[(kind, task, size)])
        if not ten_path(kind, task).exists():
            continue
        d = jload(ten_path(kind, task))
        tens[(kind, task)] = d
        v = verdict(kind, d, groups[(kind, task, '3M')])
        rows.append({**ten_row(kind, task, d), 'change_err_post_vs_3m': v['err_post_rel'],
                     'change_pos_vs_3m': v['pos_rel'], 'verdict': v['verdict'], 'verdict_reason': v['reason']})
        verdicts.append(v)
    pd.DataFrame(rows).to_csv(OUT / f'{P}_partd_capacity.csv', index=False)
    pd.DataFrame(verdicts).to_csv(OUT / f'{P}_partd_verdict.csv', index=False)
    pd.DataFrame(methods_rows(groups, tens)).to_csv(OUT / f'{P}_partd_methods.csv', index=False)
    for v in verdicts:
        print(json.dumps(v, indent=1, default=float))
    if args.figures:
        size_figure(groups, tens)
        for (kind, task), d in tens.items():
            curves(kind, task, d, groups[(kind, task, '3M')]['runs'].split(', ')[0])


if __name__ == '__main__':
    main()
