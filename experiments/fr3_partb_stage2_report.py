"""Tables and figures of Part B, stage 2 (FR3 shared-ground-truth task), from the decision files written by
experiments/run_fr3_partb_stage2.py. Nothing is trained; only the posterior figure samples (Euler x 64, seed 0).

    .venv/Scripts/python.exe experiments/fr3_partb_stage2_report.py            # tables of every finished pair
    .venv/Scripts/python.exe experiments/fr3_partb_stage2_report.py --pair 1   # + that pair's figures

Writes metrics/analysis/fr3_shared_ground_truth_convergence_seeds_stage2_{noise,ladder,test,summary}.csv,
experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_<run prefix>.{png,svg} and
experiments/figures/fmpe/posterior/partb_stage2_posterior_<run prefix>_e<chosen>.{png,svg}.
Figures are never overwritten.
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
sys.path.insert(0, str(ROOT / 'experiments'))
from experiments.run_fr3_partb_stage2 import PAIRS, flat, load, result_name, run_name  # noqa: E402

RES = ROOT / 'metrics' / 'results'
RUNS = ROOT / 'experiments' / 'runs'
OUT = ROOT / 'metrics' / 'analysis'
FIGS = ROOT / 'experiments' / 'figures' / 'fmpe'
PREFIX = 'fr3_shared_ground_truth_convergence_seeds_stage2'
LABEL = {50: '50 epochs (committed)', 75: '75 epochs', 100: '100 epochs', 150: '150 epochs', 200: '200 epochs',
         300: '300 epochs'}
COLOR = {50: '#257de0', 75: '#f47230', 100: '#00b894', 150: '#f2a600', 200: '#ee7fac', 300: '#008a17'}  # as stage 1
STYLE = {50: '-', 75: '--', 100: ':', 150: '-.', 200: (0, (6, 2, 1, 2, 1, 2)), 300: (0, (10, 3))}
METRICS = ['err_post_mean', 'err_post_median', 'err_resim_mean', 'pos_err_mm_median', 'pos_err_mm_p95',
           'rot_err_deg_median', 'rot_err_deg_p95', 'success_1mm_1deg', 'success_10mm_5deg',
           'joint_limit_violation', 'coverage_median']
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11, 'axes.labelsize': 11, 'legend.fontsize': 10})


def state(pair):
    p = OUT / f'{PREFIX}_pair{pair}.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def write_csv(name, rows):
    if not rows:
        return
    path = OUT / f'{PREFIX}_{name}.csv'
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
    print('wrote', path.relative_to(ROOT))


def stop_reason(s):
    if s.get('chosen') is None:
        return s.get('stopped', 'running')
    reason = s['stopped']
    if s.get('may_not_be_converged'):
        reason += '; 300 still a clear gain, may not be converged'
    return reason


def tables():
    noise, ladder, test, summary = [], [], [], []
    summary.append({'pair': 'stage 1', 'model': 'FMPE α = 1, 3M', 'task': 'fr3_6d', 'chosen_epochs': 300,
                    'stop_reason': 'reached 300; 300 still a clear gain, may not be converged'})
    for pair in PAIRS:
        s = state(pair)
        if s is None:
            continue
        base = {'pair': pair, 'model': s['model'], 'task': s['task']}
        for seed, r in ((0, s['reference']), (1, s['seed1'])):
            noise.append({**base, 'eval_seed': seed, **{k: r[k] for k in
                          ('err_post_mean', 'err_post_median', 'pos_err_mm_median', 'redrawn_samples')}})
        noise.append({**base, 'eval_seed': '|1 - 0|', **{k: s['noise'][k] for k in
                      ('err_post_mean', 'err_post_median', 'pos_err_mm_median')}})
        noise.append({**base, 'eval_seed': 'relative', **{k: s['noise'][k] / s['reference'][k] for k in
                      ('err_post_mean', 'err_post_median', 'pos_err_mm_median')}})
        committed = s['committed_run']
        log50 = pd.read_csv(RUNS / committed / 'log.csv')
        s50 = json.loads((RUNS / committed / 'summary.json').read_text(encoding='utf-8'))
        ladder.append({**base, 'epochs': 50, 'run': committed, 'train_seconds': s50['train_seconds'],
                       'final_train_loss': s50['train_loss'], 'final_val_loss': s50['val_loss'],
                       'gap_val_minus_train': s50['val_loss'] - s50['train_loss'],
                       'best_epoch': int(log50.val_loss.idxmin()) + 1,
                       **{k: s['reference'][k] for k in METRICS + ['redrawn_samples']},
                       'verdict': 'reference (eval seed 0)'})
        for st in s['steps']:
            ladder.append({**base, 'epochs': st['epochs'], 'run': st['run'], 'train_seconds': st['train_seconds'],
                           'final_train_loss': st['final_train_loss'], 'final_val_loss': st['final_val_loss'],
                           'gap_val_minus_train': st['gap_val_minus_train'], 'best_epoch': st['best_epoch'],
                           **{k: st[k] for k in METRICS + ['redrawn_samples']},
                           'compared_with': st['compared_with'], 'err_post_rel_vs_prev': st['err_post_rel_vs_prev'],
                           'pos_rel_vs_prev': st['pos_rel_vs_prev'], 'verdict': st['verdict'],
                           'reasons': '; '.join(st['reasons']), 'max_train_rise': st['max_train_rise'],
                           'config_diff': json.dumps(st['config_diff'], ensure_ascii=False)})
        if s.get('chosen') not in (None, 50):
            kind, task = s['kind'], s['task']
            ref_name = (f'{task}_{committed}_gtcheck_width1-1-1-1-1-1-1_eulerx64' if kind == 'cfmpe'
                        else f'{task}_{committed}_gtcheck_eulerx64')
            r50 = load(ref_name)
            rc = load(result_name(task, kind, run_name(committed, s['chosen']), 'test'))
            if r50 is not None and rc is not None:
                f50, fc = flat(r50), flat(rc)
                test.append({**base, 'epochs': 50, 'result': ref_name, **f50,
                             'inference_seconds': r50['inference_seconds']})
                test.append({**base, 'epochs': s['chosen'], 'result': result_name(task, kind, run_name(committed,
                             s['chosen']), 'test'), **fc, 'inference_seconds': rc['inference_seconds']})
                test.append({**base, 'epochs': f"{s['chosen']} vs 50",
                             **{f'{k}_rel': (fc[k] - f50[k]) / f50[k] for k in METRICS}})
        summary.append({**base, 'chosen_epochs': s.get('chosen'), 'stop_reason': stop_reason(s),
                        'train_seconds_total': sum(st['train_seconds'] for st in s['steps'])})
    write_csv('noise', noise); write_csv('ladder', ladder); write_csv('test', test); write_csv('summary', summary)
    for r in summary:
        print(r)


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


def curves(s):
    committed = s['committed_run']
    lengths = [50] + [st['epochs'] for st in s['steps']]
    logs = {e: pd.read_csv(RUNS / run_name(committed, e) / 'log.csv') for e in lengths}
    lo = min(min(l.val_loss.min(), l.train_loss.min()) for l in logs.values())
    hi = max(max(l.val_loss.max(), l.train_loss.max()) for l in logs.values())
    title = f"{s['model']}, {s['task']}"
    fig, ax = plt.subplots(3, 1, figsize=(8, 11), sharex=True, gridspec_kw={'height_ratios': [3, 3, 2]})
    for e, l in logs.items():
        x = l.epoch + 1
        for a, col in zip(ax, ('val_loss', 'train_loss', 'lr')):
            a.plot(x, l[col], color=COLOR[e], ls=STYLE[e], lw=2, label=LABEL[e])
            a.plot(x.iloc[-1], l[col].iloc[-1], 'o', color=COLOR[e], ms=7, mec='white', mew=1.2)
    for a in ax[:2]:
        a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(lo * 0.97, hi * 1.03)
    ax[2].set_xscale('log'); ax[2].set_ylim(0, 1.1e-3)
    ax[0].set_ylabel('validation flow-matching loss\n(velocity regression error, log scale)')
    ax[1].set_ylabel('training flow-matching loss\n(epoch mean, log scale)')
    ax[2].set_ylabel('learning rate\n(end of epoch)')
    ax[2].set_xlabel('epoch (log scale)')
    for a, t in zip(ax, ('(a) validation loss, every training length', '(b) training loss, every training length',
                         '(c) cosine learning rate: each length decays to zero at its own last epoch')):
        a.set_title(t, loc='left')
        a.grid(True, which='both', color='0.9', lw=0.6)
        for side in ('top', 'right'):
            a.spines[side].set_visible(False)
    h, lab = ax[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls='none', marker='o', color='0.3', ms=7)); lab.append("each run's last epoch")
    ax[0].legend(h, lab, frameon=False)
    loss_note = ('\n(cFMPE: loss over its prior family)' if s['kind'] == 'cfmpe' else '')
    fig.suptitle(f'Training length under the cosine schedule\n{title}, training seed 0; validation set = '
                 f'20,000 held-out samples{loss_note}', fontsize=11)
    fig.tight_layout()
    save(fig, FIGS / 'learning_curves' / f"partb_stage2_learning_curves_{committed[:-len('_s0')]}")


def posterior(s, device, index=(0, 1, 2)):
    import torch
    from metrics.benchmarks import load_test_conditions
    from metrics.ground_truth import ground_truth_posterior
    from robot_ik.kinematics import joint_limits
    committed, kind, task, chosen = s['committed_run'], s['kind'], s['task'], s['chosen']
    path = FIGS / 'posterior' / f"partb_stage2_posterior_{committed[:-len('_s0')]}_e{chosen}"
    if path.with_suffix('.png').exists():
        print(f'{path.name} exists already; not overwriting')
        return
    if kind == 'cfmpe':
        from experiments.evaluate_conditional_fmpe import load_run
        from experiments.fr3_fif_cfmpe_adapters import PRIOR_SPECS
        c = list(PRIOR_SPECS[task]['default'])
    else:
        from experiments.evaluate_fmpe import load_run
    lo_lim, hi_lim = (np.asarray(a, dtype=np.float64) for a in joint_limits())
    y_star, _ = load_test_conditions(task)
    gt = ground_truth_posterior(task, y_star, verbose=False)
    samples, per_pose = {}, {}
    ref_name = (f'{task}_{committed}_gtcheck_width1-1-1-1-1-1-1_eulerx64' if kind == 'cfmpe'
                else f'{task}_{committed}_gtcheck_eulerx64')
    for e, res in ((50, ref_name), (chosen, result_name(task, kind, run_name(committed, chosen), 'test'))):
        model, _ = load_run(run_name(committed, e), device)
        torch.manual_seed(0)
        y = y_star[list(index)]
        with torch.no_grad():
            x = (model.sample(y, c, 1000, steps=64, method='euler') if kind == 'cfmpe'
                 else model.sample(y, 1000, steps=64, method='euler'))
        samples[e] = x.cpu().numpy().astype(np.float64)
        with np.load(RES / f'{res}.npz') as f:
            per_pose[e] = (f['err_post'][list(index)], f['pos_err_mm_median'][list(index)])
        print(f'{e} epochs: non-finite samples in the figure {int((~np.isfinite(samples[e])).any(-1).sum())}')

    fig = plt.figure(figsize=(22, 4.3 * len(index) + 1.6), layout='constrained')
    subs = fig.subfigures(len(index) + 1, 1, height_ratios=[4.3] * len(index) + [0.7])
    handles = None
    for r, (sf, i) in enumerate(zip(subs, index)):
        row = sf.subplots(1, 7)
        (e50, p50), (ec, pc) = ((per_pose[e][0][r], per_pose[e][1][r]) for e in (50, chosen))
        sf.suptitle(f'test pose #{i}:   50 epochs: Err_post {e50:.4f}, median position error {p50:.2f} mm   |   '
                    f'{chosen} epochs: Err_post {ec:.4f}, median position error {pc:.2f} mm',
                    fontsize=12, fontweight='bold')
        for d, ax in enumerate(row):
            x = [samples[e][r][:, d] for e in (50, chosen)]
            x = [v[np.isfinite(v)] for v in x]
            lo, hi = np.quantile(np.concatenate(x + [gt[i][:, d]]), [0.002, 0.998])
            lo, hi = min(lo, lo_lim[d]), max(hi, hi_lim[d])
            pad = 0.03 * (hi - lo)
            bins = np.linspace(lo - pad, hi + pad, 50)
            ax.hist(gt[i][:, d], bins, density=True, color='0.75', label='ground truth (exact posterior, 1000 samples)')
            for e, v in zip((50, chosen), x):
                ax.hist(v, bins, density=True, histtype='step', color=COLOR[e], ls=STYLE[e], lw=1.8,
                        label=f'{s["model"]}, {LABEL[e]} (1000 samples)')
            for b in (lo_lim[d], hi_lim[d]):
                ax.axvline(b, color='k', ls='--', lw=1)
            ax.set_title(f'joint {d + 1}', fontsize=11)
            ax.set_xlabel('joint angle (rad)')
            if d == 0:
                ax.set_ylabel('density')
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
        if handles is None:
            handles = row[0].get_legend_handles_labels()
    h, lab = handles
    h.append(plt.Line2D([], [], color='k', ls='--', lw=1)); lab.append('joint limits (URDF)')
    subs[-1].legend(h, lab, loc='center', ncol=4, frameon=False, fontsize=12)
    prior = ' at the nominal prior' if kind == 'cfmpe' else ''
    fig.suptitle(f"{s['model']}, {task}: posterior joint marginals{prior}, 50 vs {chosen} epochs, test split "
                 f'(poses 0, 1, 2), Euler x 64', fontsize=14)
    save(fig, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pair', type=int, choices=sorted(PAIRS))
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    tables()
    if args.pair:
        s = state(args.pair)
        curves(s)
        if s.get('chosen') not in (None, 50):
            posterior(s, args.device)


if __name__ == '__main__':
    main()
