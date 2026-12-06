"""Part B, stage 2 of the FR3 shared-ground-truth task: the training-length ladder of one model-task pair
(docs/reports/*_fr3-shared-ground-truth-convergence-seeds.md). Cosine schedule (the trainers' default).

    bash scripts/install_fr3_ground_truth.sh &&         .venv/Scripts/python.exe experiments/run_fr3_partb_stage2.py 1      # pair 1 (FMPE a=1 3M, fr3_5d)

Every result is checked against the verified gt_sha256 of its split.

Per pair:
  0. re-score the committed 50-epoch run on validation, eval seeds 0 and 1 (names *_partb, *_partb_evalseed1);
     seed 0 is the reference, |seed 1 - seed 0| the pair's noise; stop if the noise is above 5% / 10%;
  1. the ladder (FMPE 100 -> 200 -> 300, cFMPE 75 -> 100 -> 150 -> 200 -> 300), each length trained from
     scratch with every setting of the committed config.json except epochs and run name, evaluated on
     validation (Euler x 64, eval seed 0, --redraw-nonfinite), then checked in this order: problem, overfitting,
     converged, still improving;
  2. the chosen length (the longest clear gain) on test, if it is not 50.

One GPU job at a time; before each training run nvidia-smi must show no compute process. Finished steps
are skipped, so the script can be restarted. The decisions are written to
metrics/analysis/fr3_shared_ground_truth_convergence_seeds_stage2_pair<N>.json.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'metrics' / 'results'
RUNS = ROOT / 'experiments' / 'runs'
OUT = ROOT / 'metrics' / 'analysis'
PY = sys.executable
CFMPE_TAG = 'width1-1-1-1-1-1-1'
CLEAR_POST, CLEAR_POS = 0.05, 0.10
VAL_TOL = 1e-4  # val loss; far below the change between rungs

PAIRS = {  # pair: (model label, task, committed run, kind, ladder)
    1: ('FMPE α = 1, 3M', 'fr3_5d', 'fr3_5d_fmpe_s0', 'fmpe', [100, 200, 300]),
    2: ('FMPE α = 0, 3M', 'fr3_6d', 'fr3_6d_fmpe_a0_s0', 'fmpe', [100, 200, 300]),
    3: ('FMPE α = 0, 3M', 'fr3_5d', 'fr3_5d_fmpe_a0_s0', 'fmpe', [100, 200, 300]),
    4: ('cFMPE', 'fr3_6d', 'fr3_6d_cfmpe_s0', 'cfmpe', [75, 100, 150, 200, 300]),
    5: ('cFMPE', 'fr3_5d', 'fr3_5d_cfmpe_s0', 'cfmpe', [75, 100, 150, 200, 300]),
    6: ('FMPE α = 1, 1M', 'fr3_6d', 'fr3_6d_fmpe_p1000000_s0', 'fmpe', [100, 200, 300]),
    7: ('FMPE α = 1, 1M', 'fr3_5d', 'fr3_5d_fmpe_p1000000_s0', 'fmpe', [100, 200, 300]),
}
GT_VAL = {'fr3_6d': '28a1c3cb09ac0a98cae41165ac7a991bba47eb861bd69ce3c205756b9dcefe3b',
          'fr3_5d': '90a6fa733143b6a1d8da5679857a327beca5bf08ccf8d80f7751bd0fc384182a'}
GT_TEST = {'fr3_6d': '711109df632d22444df9f80fbe87ac994d71687e44c6b6796eddaa4777c01063',
           'fr3_5d': 'bf60146d296ef6541c2f33224b26f9c6bcebe5604c4e62ef4b207fa99b80ecc8'}


def run_name(committed, epochs):
    return committed if epochs == 50 else committed[:-len('_s0')] + f'_e{epochs}_s0'


def result_name(task, kind, name, split):
    tag = f'_{CFMPE_TAG}' if kind == 'cfmpe' else ''
    return f'{task}_{name}{tag}_eulerx64' + ('_val' if split == 'val' else '')


def load(name):
    p = RES / f'{name}.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def flat(r):
    """fr3_5d results have the tool-axis error (axis_err_deg) in place of the rotation error; both are
    reported under rot_err_deg_*."""
    if 'rot_err_deg' not in r:
        r = {**r, 'rot_err_deg': r['axis_err_deg']}
    return {
        'err_post_mean': r['err_post']['mean'], 'err_post_median': r['err_post']['median'],
        'err_resim_mean': r['err_resim']['mean'],
        'pos_err_mm_median': r['pos_err_mm']['median'], 'pos_err_mm_p95': r['pos_err_mm']['p95'],
        'rot_err_deg_median': r['rot_err_deg']['median'], 'rot_err_deg_p95': r['rot_err_deg']['p95'],
        'success_1mm_1deg': r['success_rate']['1mm_1deg'], 'success_10mm_5deg': r['success_rate']['10mm_5deg'],
        'joint_limit_violation': r['joint_limit_violation_fraction'], 'coverage_median': r['coverage']['median'],
        'redrawn_samples': r.get('n_redrawn_nonfinite'), 'gt_sha256': r.get('gt_sha256'),
    }


def sh(cmd):
    print('[run]', ' '.join(map(str, cmd)), time.strftime('%H:%M:%S'), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def gpu_free(wait_minutes=30):
    """True once nvidia-smi lists no compute process (polls every 30 s, up to wait_minutes)."""
    for i in range(wait_minutes * 2 + 1):
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,name', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
        if not out:
            return True
        print(f'[gpu busy] {out}', flush=True)
        time.sleep(30)
    return False


def evaluate(kind, run, split, seed, name=None):
    if kind == 'fmpe':
        cmd = [PY, '-u', 'experiments/evaluate_fmpe.py', run, '--split', split, '--solver', 'euler:64',
               '--device', 'cuda', '--seed', seed, '--redraw-nonfinite']
    else:
        cmd = [PY, '-u', 'experiments/evaluate_conditional_fmpe.py', run, '--split', split, '--device', 'cuda',
               '--threads', 4, '--seed', seed, '--solver', 'euler:64', '--chunk', 8192, '--redraw-nonfinite']
    if name:
        cmd += ['--name', name]
    sh(cmd)


def train(kind, cfg, name, epochs):
    if kind == 'fmpe':
        sh([PY, '-u', 'experiments/train_fmpe.py', '--problem', cfg['problem'], '--alpha', cfg['alpha'],
            '--param-budget', cfg['param_budget'], '--epochs', epochs, '--seed', cfg['seed'], '--device', 'cuda',
            '--run-name', name])
    else:
        sh([PY, '-u', 'experiments/train_conditional_fmpe.py', '--problem', cfg['problem'], '--run-name', name,
            '--device', 'cuda', '--threads', cfg['threads'], '--seed', cfg['seed'],
            '--param-budget', cfg['param_budget'], '--n-train', cfg['n_train'], '--n-val', cfg['n_val'],
            '--epochs', epochs, '--batch-size', cfg['batch_size'], '--alpha', cfg['alpha'],
            '--nominal-fraction', cfg['nominal_fraction']])


def config_diff(committed_cfg, new_cfg):
    ignore = {'epochs', 'run_name', 'run'}
    keys = sorted(set(committed_cfg) | set(new_cfg))
    return {k: [committed_cfg.get(k), new_cfg.get(k)] for k in keys
            if k not in ignore and committed_cfg.get(k) != new_cfg.get(k)}


def train_stats(run):
    log = pd.read_csv(RUNS / run / 'log.csv')
    s = json.loads((RUNS / run / 'summary.json').read_text(encoding='utf-8'))
    tr = log.train_loss.to_numpy()
    finite = bool(np.isfinite(log[['train_loss', 'val_loss']].to_numpy()).all())
    rise = np.diff(tr)
    return {'train_seconds': s['train_seconds'], 'final_train_loss': s['train_loss'], 'final_val_loss': s['val_loss'],
            'gap_val_minus_train': s['val_loss'] - s['train_loss'], 'epochs_logged': len(log),
            'best_epoch': int(log.val_loss.idxmin()) + 1, 'losses_finite': finite,
            'last_minus_lowest_val': float(log.val_loss.iloc[-1] - log.val_loss.min()),
            'max_train_rise': float(rise.max()) if len(rise) else 0.0,
            'max_train_rise_epoch': int(rise.argmax()) + 2 if len(rise) else None,
            'max_val_rise': float(np.diff(log.val_loss.to_numpy()).max()),
            # did not recover: the last epoch is more than 1% above the run's lowest train loss
            'train_unrecovered': bool(tr[-1] > 1.01 * np.nanmin(tr))}


def judge(new, old, ref, noise, stats, epochs):
    """Stage 2 checks, in order. Returns (verdict, reasons, d_post, d_pos)."""
    d_post = (new['err_post_mean'] - old['err_post_mean']) / old['err_post_mean']
    d_pos = (new['pos_err_mm_median'] - old['pos_err_mm_median']) / old['pos_err_mm_median']
    problems = []
    if not stats['losses_finite']:
        problems.append('non-finite loss')
    if stats['train_unrecovered']:
        problems.append(f"train loss spiked and did not recover (last epoch above 1.01 x lowest)")
    red, red_ref = new['redrawn_samples'] or 0, ref['redrawn_samples'] or 0
    if red > 10 or red > 5 * max(red_ref, 1):  # a reference of 0 counts as 1
        problems.append(f'redrawn samples {red} (reference {red_ref})')
    if new['joint_limit_violation'] - old['joint_limit_violation'] > 0.02:
        problems.append('joint-limit violation up by '
                        f"{100 * (new['joint_limit_violation'] - old['joint_limit_violation']):.2f} pp")
    if (d_post <= -CLEAR_POST and d_pos >= CLEAR_POS) or (d_pos <= -CLEAR_POS and d_post >= CLEAR_POST):
        problems.append(f'mixed: Err_post {d_post:+.1%}, median position error {d_pos:+.1%}')
    if problems:
        return 'problem', problems, d_post, d_pos
    over = []
    # tolerance (user decision after pair 1): a last epoch within VAL_TOL of the lowest val loss counts as lowest
    if stats['best_epoch'] != epochs and stats['last_minus_lowest_val'] > VAL_TOL:
        over.append(f"lowest val loss at epoch {stats['best_epoch']}, not {epochs} "
                    f"(last epoch {stats['last_minus_lowest_val']:.2e} above it, tolerance {VAL_TOL:g})")
    for k, label in (('err_post_mean', 'Err_post'), ('pos_err_mm_median', 'median position error')):
        if new[k] - old[k] > noise[k]:
            over.append(f'{label} worse beyond noise ({(new[k] - old[k]) / old[k]:+.1%})')
    if over:
        return 'overfitting', over, d_post, d_pos
    better = [k for k in ('err_post_mean', 'pos_err_mm_median') if old[k] - new[k] > noise[k]]
    if not better:
        return 'converged', ['not better beyond noise on either metric'], d_post, d_pos
    clear = (d_post <= -CLEAR_POST or d_pos <= -CLEAR_POS) and d_post < CLEAR_POST and d_pos < CLEAR_POS
    return ('clear gain' if clear else 'beyond noise'), [f'better beyond noise on {", ".join(better)}'], d_post, d_pos


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pair', type=int, choices=sorted(PAIRS))
    args = p.parse_args()
    label, task, committed, kind, ladder = PAIRS[args.pair]
    state_path = OUT / f'fr3_shared_ground_truth_convergence_seeds_stage2_pair{args.pair}.json'
    state = {'pair': args.pair, 'model': label, 'task': task, 'committed_run': committed, 'kind': kind,
             'ladder': ladder, 'steps': []}

    def save_state():
        state_path.write_text(json.dumps(state, indent=2, default=float), encoding='utf-8')

    cfg0 = json.loads((RUNS / committed / 'config.json').read_text(encoding='utf-8'))

    # 0. reference and noise
    names = {s: f'{committed}_partb' + ('_evalseed1' if s else '') for s in (0, 1)}
    for s, n in names.items():
        if load(result_name(task, kind, n, 'val')) is None:
            evaluate(kind, committed, 'val', s, n)
    r0, r1 = (flat(load(result_name(task, kind, names[s], 'val'))) for s in (0, 1))
    for r in (r0, r1):
        assert r['gt_sha256'] == GT_VAL[task], f"unverified ground truth {r['gt_sha256']}"
    noise = {k: abs(r1[k] - r0[k]) for k in r0 if isinstance(r0[k], float)}
    rel = {k: noise[k] / r0[k] for k in ('err_post_mean', 'pos_err_mm_median')}
    state.update(reference=r0, seed1=r1, noise=noise, noise_rel=rel)
    if rel['err_post_mean'] > CLEAR_POST or rel['pos_err_mm_median'] > CLEAR_POS:
        state.update(stopped='noise above 5% / 10%', chosen=None)
        save_state()
        print('[stop] noise too large', rel)
        return
    save_state()

    # 1. the ladder
    prev, prev_e, chosen = r0, 50, 50
    for e in ladder:
        run = run_name(committed, e)
        if not (RUNS / run / 'model.pt').exists() or not (RUNS / run / 'summary.json').exists():
            if not gpu_free():
                state.update(stopped='GPU not free', chosen=None)
                save_state()
                raise SystemExit('GPU not free')
            train(kind, cfg0, run, e)
        cfg = json.loads((RUNS / run / 'config.json').read_text(encoding='utf-8'))
        if load(result_name(task, kind, run, 'val')) is None:
            evaluate(kind, run, 'val', 0)
        new = flat(load(result_name(task, kind, run, 'val')))
        assert new['gt_sha256'] == GT_VAL[task]
        stats = train_stats(run)
        verdict, reasons, d_post, d_pos = judge(new, prev, r0, noise, stats, e)
        state['steps'].append({'epochs': e, 'run': run, 'compared_with': prev_e, 'verdict': verdict,
                               'reasons': reasons, 'err_post_rel_vs_prev': d_post, 'pos_rel_vs_prev': d_pos,
                               'config_diff': config_diff(cfg0, cfg), **stats, **new})
        print(f'[{e} vs {prev_e}] {verdict}: {reasons}  Err_post {d_post:+.2%}  pos {d_pos:+.2%}', flush=True)
        save_state()
        if verdict == 'problem':
            state.update(stopped=f'problem at {e} epochs', chosen=None)
            save_state()
            return
        if verdict == 'clear gain':
            chosen = e
        if verdict in ('overfitting', 'converged'):
            state['stopped'] = f'{verdict} at {e} epochs'
            break
        prev, prev_e = new, e
    else:
        state['stopped'] = 'reached 300'
    state['chosen'] = chosen
    state['may_not_be_converged'] = bool(state['steps'] and state['steps'][-1]['epochs'] == 300
                                         and state['steps'][-1]['verdict'] == 'clear gain')
    save_state()

    # 2. test, chosen length only
    if chosen != 50:
        run = run_name(committed, chosen)
        if load(result_name(task, kind, run, 'test')) is None:
            evaluate(kind, run, 'test', 0)
        t = flat(load(result_name(task, kind, run, 'test')))
        assert t['gt_sha256'] == GT_TEST[task]
    print(f'[done pair {args.pair}] chosen {chosen}, {state["stopped"]}', time.strftime('%H:%M:%S'), flush=True)


if __name__ == '__main__':
    main()
