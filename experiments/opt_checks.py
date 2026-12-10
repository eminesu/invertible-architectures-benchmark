"""The fmpe_checks.py analysis for the post-training optimisation methods (FR3 Task 2):
sampling (midpoint 32, latent scale 0.25), refinement (clamp, DLS 10, LM 30).
Only the base checkpoints fmpe_e300_s0 / s1_d0 / s2_d0 and cfmpe_e300_s0, on fr3_6d and fr3_5d.
Needs experiments/fmpe_checks.py next to it and an up-to-date main.
    python experiments/opt_checks.py              # statistics + missing calibration (GPU, resumable)
    python experiments/opt_checks.py --no-calib   # statistics on committed results only
Writes to metrics/analysis/opt_checks/."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'experiments'))
from fmpe_checks import RES, GT, W, glrt, glrt_interaction, holm, bootstrap_means

OUT = ROOT/'metrics/analysis/opt_checks'
N_POSE, N_SAMPLES, SOLVERS = 1000, 1000, {'eulerx64': ('euler', 64), 'midpointx32': ('midpoint', 32)}
DAMPING, DLS_STEPS, LM_STEPS = 0.1, 10, 30
MODELS = {'FMPE': ['fmpe_e300_s0', 'fmpe_e300_s1_d0', 'fmpe_e300_s2_d0'], 'cFMPE': ['cfmpe_e300_s0']}
# only the eight base checkpoints (both tasks x these four runs); no fine-tuned checkpoints
# method -> (result file ending, refinement)
METHODS = {
    'raw': ('eulerx64', None),
    'midpoint32': ('midpointx32', None),
    'latent0.25': ('eulerx64_ls0.25', None),
    'clamp': ('eulerx64_clamp', 'clamp'),
    'DLS10': ('eulerx64_dls10_lam0.1', 'dls'),
    'LM30': ('eulerx64_lm30_lam0.1', 'lm'),
}
PAIRS = [(m, 'raw') for m in METHODS if m != 'raw'] + [('LM30', 'DLS10')]
METRICS = ['err_post', 'err_resim', 'pos_err_mm_median', 'success_1mm_1deg', 'success_10mm_5deg',
           'joint_limit_violation', 'calib_marginal', 'calib_joint']

def calib_file(task, run, method):
    """committed calibration exists for raw and latent0.25; the rest is computed here"""
    ending = METHODS[method][0]
    if method in ('raw', 'latent0.25'):
        return RES/f'{task}_{task}_{run}_t2_{ending}_calibration.npz'
    return OUT/'calibration'/f'{task}_{run}_{method}_calibration.npz'

def run_calibration(task, run, device):
    todo = [m for m in METHODS if not calib_file(task, run, m).exists() and m not in ('raw', 'latent0.25')]
    if not todo:
        return
    import torch
    from experiments.refine_fr3_task2 import build_sampler
    from metrics.benchmarks import load_test_conditions
    from metrics.calibration import calibration_report, save
    from robot_ik import refine as F
    y, x_true = load_test_conditions(task)
    y, x_true = np.asarray(y[:N_POSE], dtype=np.float32), np.asarray(x_true[:N_POSE])
    gt = list(np.load(ROOT/'metrics/ground_truth/fr3'/GT[task])['samples'][:N_POSE])
    dim = task[-2:]
    # methods that share a checkpoint and solver share one set of raw samples
    groups = {}
    for m in todo:
        groups.setdefault(METHODS[m][0].split('_')[0], []).append(m)
    for solver, methods in groups.items():
        ckpt = f'{task}_{run}'
        if not (ROOT/'experiments/runs'/ckpt/'model.pt').exists():
            print('no checkpoint, skipped:', ckpt); continue
        method, steps = SOLVERS[solver]
        sample = build_sampler(ckpt, device, method, steps, {'n': 0})[0]
        torch.manual_seed(0)
        with torch.no_grad():
            x = np.asarray(sample(y, N_SAMPLES).detach().cpu(), dtype=np.float64)
        for m in methods:
            kind = METHODS[m][1]
            if kind is None:
                xm = x
            elif kind == 'clamp':
                xm = F.clamp(x)
            elif kind == 'dls':
                xm = F.dls(dim, x, y, DLS_STEPS, DAMPING, device=device, chunk=100_000)[0][DLS_STEPS]
            else:
                xm = F.lm(dim, x, y, LM_STEPS, DAMPING, device=device, chunk=100_000)[0][LM_STEPS]
            rep = calibration_report(xm, x_true, gt)
            print(f"{task} {run} {m}: marginal {rep['marginal']['signed_error']:+.3f}  "
                  f"joint {rep['joint']['signed_error']:+.3f}  spread x{rep['spread_vs_ground_truth']['median_ratio']:.2f}", flush=True)
            save(rep, OUT/'calibration', task, f'{run}_{m}')

def per_pose(task, run, method, metric):
    ending = METHODS[method][0]
    if metric.startswith('calib'):
        f = calib_file(task, run, method)
        if not f.exists():
            return None
        z = np.load(f); lv = np.linspace(0.05, 0.95, 19)
        if metric == 'calib_marginal':
            return ((np.abs(z['ranks'] - 0.5)[..., None] <= lv/2) - lv).mean((1, 2))
        return ((z['alpha_star'][:, None] <= lv) - lv).mean(1)
    tag = W if run.startswith('cfmpe') else ''
    f = RES/f'{task}_{task}_{run}_t2{tag}_{ending}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    if metric not in z.files:                  # success rates of the unrefined samples are in the *_raw files
        f = f.with_name(f.stem + '_raw.npz')
        if not f.exists():
            return None
        z = np.load(f)
    return z[metric].astype(float) if metric in z.files else None

def load(task, model, method, metric):
    """{run: (n_pose,)} for the seeds that have this result"""
    out = {run: per_pose(task, run, method, metric) for run in MODELS[model]}
    return {r: v for r, v in out.items() if v is not None and len(v) == N_POSE}

def p_value(a, b):
    return 1.0 if np.allclose(a, b) else glrt([a, b])

def statistics():
    rng = np.random.default_rng(0)
    ci = lambda v: np.percentile(bootstrap_means(v, rng), [2.5, 97.5])
    summary, pairs, models, spread = [], [], [], []
    for task in GT:
        share = np.load(ROOT/'metrics/ground_truth/fr3'/GT[task])['diag_in_box_share']
        bins = np.searchsorted(np.quantile(share, [1/3, 2/3]), share)
        for model in MODELS:
            for metric in METRICS:
                for m in METHODS:
                    data = load(task, model, m, metric)
                    if not data:
                        continue
                    seeds = np.stack(list(data.values()))
                    lo, hi = ci(seeds.mean(0))
                    summary.append([task, model, metric, m, len(seeds), seeds.mean(), lo, hi,
                                    seeds.mean(1).std(ddof=1) if len(seeds) > 1 else np.nan])
                rows = []
                for a, b in PAIRS:
                    da, db = load(task, model, a, metric), load(task, model, b, metric)
                    runs = [r for r in da if r in db]          # paired: same checkpoint seed, same poses
                    if not runs:
                        continue
                    A, B_ = np.stack([da[r] for r in runs]), np.stack([db[r] for r in runs])
                    d = (A - B_).mean(0)
                    per_seed = (A - B_).mean(1)
                    interaction = np.nan if np.allclose(A, B_) or np.allclose((A - B_), 0) else glrt_interaction([A, B_], bins)
                    rows.append([task, model, metric, a, b, len(runs), d.mean(), *ci(d),
                                 bool((per_seed > 0).all() or (per_seed < 0).all()) if len(runs) > 1 else np.nan,
                                 d[bins == 0].mean(), d[bins == 1].mean(), d[bins == 2].mean(), interaction, p_value(A, B_)])
                if rows:
                    for r, p in zip(rows, holm([r[-1] for r in rows])):
                        pairs.append(r + [p])
        for metric in METRICS:                                  # FMPE vs cFMPE under each method
            for m in METHODS:
                a, b = load(task, 'FMPE', m, metric), load(task, 'cFMPE', m, metric)
                if a and b:
                    A, B_ = np.stack(list(a.values())), np.stack(list(b.values()))
                    d = A.mean(0) - B_.mean(0)
                    models.append([task, metric, m, d.mean(), *ci(d), p_value(A, B_)])
        for model, runs in MODELS.items():                      # posterior width against the ground truth
            for m in METHODS:
                r = [json.loads(calib_file(task, run, m).with_suffix('.json').read_text())['spread_vs_ground_truth']['median_ratio']
                     for run in runs if calib_file(task, run, m).with_suffix('.json').exists()]
                if r:
                    spread.append([task, model, m, len(r), np.mean(r)])
    for name, rows, cols in [
            ('summary', summary, 'task model metric method n_seeds estimate ci_lo ci_hi seed_std'),
            ('pairs', pairs, 'task model metric method baseline n_seeds difference ci_lo ci_hi same_sign_all_seeds '
                             'diff_hard diff_medium diff_easy p_depends_on_difficulty p p_holm'),
            ('fmpe_vs_cfmpe', models, 'task metric method fmpe_minus_cfmpe ci_lo ci_hi p'),
            ('spread', spread, 'task model method n_seeds spread_over_ground_truth')]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(OUT/f'{name}.csv', index=False)
    print('wrote CSVs to', OUT)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--no-calib', action='store_true')
    p.add_argument('--device', default=None)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.no_calib:
        import torch
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print('device:', device)
        for task in GT:
            for runs in MODELS.values():
                for run in runs:
                    run_calibration(task, run, device)
    statistics()