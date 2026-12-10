"""All checks for FMPE / cFMPE and their variants on FR3: calibration (confidence), bootstrap
uncertainty, seed spread, effect of training length / model size, significance (book 4.3),
dependence on pose difficulty, ODE solver variants.
    python experiments/fmpe_checks.py              # everything (calibration samples on GPU, resumable)
    python experiments/fmpe_checks.py --no-calib   # statistics on committed result files only
Needs numpy pandas scipy matplotlib torch. Writes to metrics/analysis/fmpe_checks/."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
RES, OUT = ROOT/'metrics/results', ROOT/'metrics/analysis/fmpe_checks'
GT = {'fr3_6d': 'gt_fr3_6d_n1000_s777_fb7720ec0b.npz', 'fr3_5d': 'gt_fr3_5d_n1000_s777_f0b43cd65f.npz'}
W = '_width1-1-1-1-1-1-1'
B, N_SAMPLES, N_POSE, SOLVER = 10000, 1000, 1000, ('euler', 64)
SEEDS = ('s0', 's1_d0', 's2_d0')

def variants():
    """label -> list of (run name without task prefix, result name without task prefix), one per seed"""
    v = {}
    def fm(label, stem, seeds=('s0',), check=False):
        v[label] = [(f'{stem}{s}', f'{stem}{s}{"_gtcheck" if check else ""}_eulerx64') for s in seeds]
    def cf(label, stem, seeds=('s0',), check=False):
        v[label] = [(f'{stem}{s}', f'{stem}{s}{"_gtcheck" if check else ""}{W}_eulerx64') for s in seeds]
    fm('FMPE a1 3M 50ep', 'fmpe_', check=True)
    fm('FMPE a1 3M 100ep', 'fmpe_e100_')
    fm('FMPE a1 3M 200ep', 'fmpe_e200_')
    fm('FMPE a1 3M 300ep', 'fmpe_e300_', SEEDS)
    fm('FMPE a1 300k 50ep', 'fmpe_p300000_', check=True)
    fm('FMPE a1 1M 50ep', 'fmpe_p1000000_', check=True)
    fm('FMPE a1 1M 300ep', 'fmpe_p1000000_e300_', SEEDS)
    fm('FMPE a1 10M 300ep', 'fmpe_p10000000_e300_')
    fm('FMPE a0 3M 50ep', 'fmpe_a0_', check=True)
    fm('FMPE a0 3M 200ep', 'fmpe_a0_e200_', SEEDS)
    cf('cFMPE 3M 50ep', 'cfmpe_', check=True)
    cf('cFMPE 3M 300ep', 'cfmpe_e300_', SEEDS)
    cf('cFMPE 10M 300ep', 'cfmpe_p10000000_e300_')
    return v

PAIRS = [('FMPE a1 3M 300ep', 'cFMPE 3M 300ep'), ('FMPE a1 3M 300ep', 'FMPE a0 3M 200ep'),
         ('FMPE a0 3M 200ep', 'cFMPE 3M 300ep'),
         ('FMPE a1 3M 300ep', 'FMPE a1 1M 300ep'), ('FMPE a1 10M 300ep', 'FMPE a1 3M 300ep'),
         ('cFMPE 10M 300ep', 'cFMPE 3M 300ep'), ('FMPE a1 10M 300ep', 'cFMPE 10M 300ep'),
         ('FMPE a1 3M 300ep', 'FMPE a1 3M 50ep'), ('FMPE a0 3M 200ep', 'FMPE a0 3M 50ep'),
         ('cFMPE 3M 300ep', 'cFMPE 3M 50ep')]
MAIN = ['FMPE a1 3M 300ep', 'FMPE a0 3M 200ep', 'cFMPE 3M 300ep']

# ---------------- calibration ----------------
def run_calibration(task, run, device):
    out = OUT/'calibration'
    if (out/f'{task}_{run}_calibration.npz').exists():
        return
    ckpt = ROOT/'experiments/runs'/f'{task}_{run}'/'model.pt'
    if not ckpt.exists():
        return print('no checkpoint, skipped:', task, run)
    import torch
    from metrics.benchmarks import load_test_conditions
    from metrics.calibration import calibration_report, save
    y, x_true = load_test_conditions(task)
    y = torch.as_tensor(np.asarray(y[:N_POSE], dtype=np.float32), device=device)
    torch.manual_seed(0)
    method, steps = SOLVER
    with torch.no_grad():
        if run.startswith('cfmpe'):
            from experiments.evaluate_conditional_fmpe import load_run
            model = load_run(f'{task}_{run}', device)[0]
            x = model.sample(y, np.ones(7, np.float32), N_SAMPLES, steps=steps, method=method, chunk=8192)
        else:
            from experiments.evaluate_fmpe import load_run
            model = load_run(f'{task}_{run}', device)[0]
            x = model.sample(y, N_SAMPLES, steps=steps, method=method, chunk=8192)
    gt = np.load(ROOT/'metrics/ground_truth/fr3'/GT[task])['samples'][:N_POSE]
    rep = calibration_report(x, x_true[:N_POSE], list(gt))
    save(rep, out, task, run)
    print(f"calibration {task} {run}: marginal {rep['marginal']['signed_error']:+.3f}  joint {rep['joint']['signed_error']:+.3f}", flush=True)

# ---------------- per-pose values ----------------
def per_pose(task, run, result, metric):
    """one value per test pose, or None if the file is missing"""
    if metric.startswith('calib'):
        f = OUT/'calibration'/f'{task}_{run}_calibration.npz'
        if not f.exists():
            return None
        z = np.load(f); lv = np.linspace(0.05, 0.95, 19)
        if metric == 'calib_marginal':     # mean over poses = the repo's marginal signed_error
            hit = np.abs(z['ranks'] - 0.5)[..., None] <= lv/2
            return (hit - lv).mean((1, 2))
        return ((z['alpha_star'][:, None] <= lv) - lv).mean(1)
    f = RES/f'{task}_{task}_{result}.npz'
    if not f.exists():
        return None
    z = np.load(f)
    return z['err_post'] if metric == 'err_post' else np.log(z['pos_err_mm_median'])

def load(task, label, metric):
    """(n_seed, n_pose) or None"""
    rows = [per_pose(task, run, res, metric) for run, res in variants()[label]]
    rows = [r for r in rows if r is not None]
    return np.stack(rows) if rows else None

# ---------------- statistics ----------------
def loglik(Y, fitted):   # exact ML for  Y = fixed + pose effect + noise  (balanced, book eq. 4.10)
    n, k = Y.shape
    R = Y - fitted; rbar = R.mean(1, keepdims=True)
    ssw, ssb = ((R - rbar)**2).sum(), k*(rbar**2).sum()
    s2, tau = ssw/(n*(k-1)), ssb/n
    if tau < s2:
        s2 = tau = (ssw + ssb)/(n*k)
    return -0.5*(n*(k-1)*np.log(s2) + n*np.log(tau))

def table(vals):
    return (np.concatenate(vals).T, np.concatenate([[j]*len(v) for j, v in enumerate(vals)]))

def means(Y, cols, rows=slice(None)):
    return np.array([Y[rows][:, cols == j].mean() for j in cols])

def glrt(vals):                      # H0: all models equal
    Y, c = table(vals)
    W_ = 2*(loglik(Y, means(Y, c)[None]) - loglik(Y, Y.mean()))
    return chi2.sf(max(W_, 0), len(vals) - 1)

def glrt_interaction(vals, bins):    # H0: model gap is the same for hard / medium / easy poses
    Y, c = table(vals)
    full, add = np.empty_like(Y), np.empty_like(Y)
    for lab in range(3):
        r = bins == lab
        full[r] = means(Y, c, r)
        add[r] = means(Y, c) + Y[r].mean() - Y.mean()
    return chi2.sf(max(2*(loglik(Y, full) - loglik(Y, add)), 0), 2*(len(vals) - 1))

def holm(p):
    p = np.asarray(p); order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p)))*p[order])
    out = np.empty_like(p); out[order] = np.minimum(adj, 1)
    return out

def bootstrap_means(v, rng):         # v (n_pose,): B virtual test sets drawn with replacement
    return v[rng.integers(0, len(v), (B, len(v)))].mean(1)

def statistics():
    rng = np.random.default_rng(0)
    back = lambda m, a: np.exp(a) if m == 'log_pos' else a
    summary, seeds, pairs, diff, solvers = [], [], [], [], []
    for task in GT:
        share = np.load(ROOT/'metrics/ground_truth/fr3'/GT[task])['diag_in_box_share']
        bins = np.searchsorted(np.quantile(share, [1/3, 2/3]), share)
        for metric in ['err_post', 'log_pos', 'calib_marginal', 'calib_joint']:
            data = {l: load(task, l, metric) for l in variants()}
            data = {l: v for l, v in data.items() if v is not None}
            for l, v in data.items():
                bm = bootstrap_means(v.mean(0), rng)
                lo, hi = np.percentile(bm, [2.5, 97.5])
                summary.append([task, metric, l, len(v), back(metric, v.mean()), back(metric, lo), back(metric, hi), bm.std()])
                if len(v) > 1:       # training randomness: spread of the per-seed means
                    s = back(metric, v.mean(1))
                    seeds.append([task, metric, l, len(v), s.mean(), s.std(ddof=1), s.max() - s.min()])
            rows = []
            for a, b in PAIRS:
                if a not in data or b not in data:
                    continue
                d = data[a].mean(0) - data[b].mean(0)
                lo, hi = np.percentile(bootstrap_means(d, rng), [2.5, 97.5])
                rows.append([task, metric, a, b, len(data[a]), len(data[b]), back(metric, d.mean()),
                             back(metric, lo), back(metric, hi), glrt([data[a], data[b]])])
            if rows:
                for r, p in zip(rows, holm([r[-1] for r in rows])):
                    pairs.append(r + [p])
            if all(l in data for l in MAIN):
                main = [data[l] for l in MAIN]
                diff.append([task, metric, glrt(main), glrt_interaction(main, bins)])
        # ODE solver variants, validation split (200 poses), 50-epoch seed-0 models
        for model, suf in [('fmpe_s0', ''), ('cfmpe_s0', W)]:
            base = RES/f'{task}_{task}_{model}{suf}_eulerx64_val.npz'
            for sol in ['eulerx32', 'midpointx8', 'midpointx16', 'midpointx32']:
                f = RES/f'{task}_{task}_{model}{suf}_{sol}_val.npz'
                if not (f.exists() and base.exists()):
                    continue
                a, b = np.load(f), np.load(base)
                for metric, key in [('err_post', 'err_post'), ('log_pos', 'pos_err_mm_median')]:
                    va, vb = a[key], b[key]
                    if metric == 'log_pos':
                        va, vb = np.log(va), np.log(vb)
                    d = va - vb
                    lo, hi = np.percentile(bootstrap_means(d, rng), [2.5, 97.5])
                    solvers.append([task, model, metric, sol, 'eulerx64', back(metric, d.mean()),
                                    back(metric, lo), back(metric, hi), glrt([va[None], vb[None]])])
    for name, rows, cols in [
            ('summary', summary, 'task metric model n_seeds estimate ci_lo ci_hi bootstrap_std'),
            ('seeds', seeds, 'task metric model n_seeds mean std range'),
            ('pairs', pairs, 'task metric a b seeds_a seeds_b a_vs_b ci_lo ci_hi p p_holm'),
            ('difficulty', diff, 'task metric p_three_models_equal p_gap_depends_on_difficulty'),
            ('solvers', solvers, 'task model metric solver baseline solver_vs_baseline ci_lo ci_hi p')]:
        pd.DataFrame(rows, columns=cols.split()).to_csv(OUT/f'{name}.csv', index=False)
    print('wrote CSVs to', OUT)

def plots():
    import matplotlib
    matplotlib.use('Agg')
    from metrics.calibration import plot
    for task in GT:
        reps = {}
        for label in MAIN:
            run = variants()[label][0][0]
            f = OUT/'calibration'/f'{task}_{run}_calibration'
            if f.with_suffix('.json').exists():
                rep = json.loads(f.with_suffix('.json').read_text())
                rep['_arrays'] = dict(np.load(f.with_suffix('.npz')))
                reps[label] = rep
        if reps:
            plot(reps, OUT/f'{task}_calibration.png')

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
            for runs in variants().values():
                for run, _ in runs:
                    run_calibration(task, run, device)
        plots()
    statistics()