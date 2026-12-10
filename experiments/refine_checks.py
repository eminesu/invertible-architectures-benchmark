"""Raw vs refined (clamp / DLS 10 / LM 30) on the Task 2 result files: bootstrap CI (book 3.3.2) and paired
significance (book 4.3 GLRT + Wilcoxon) on the same 1000 test poses.
    python experiments/refine_checks.py
Needs numpy pandas scipy. Reads metrics/results, writes metrics/analysis/fmpe_checks/refine_pairs.csv.
Reuses glrt / holm / bootstrap_means from experiments/fmpe_checks.py."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fmpe_checks as F

W = F.W
MODELS = {  # label -> (run stem, filename infix, seeds)
    'FMPE a1 3M 300ep': ('fmpe_e300_', '', F.SEEDS),
    'cFMPE 3M 300ep': ('cfmpe_e300_', W, ('s0',)),   # refinement was only run for seed 0
}
ARMS = {'raw': 'raw', 'clamp': 'clamp', 'DLS10': 'dls10_lam0.1', 'LM30': 'lm30_lam0.1'}
COMPARE = [('clamp', 'raw'), ('DLS10', 'raw'), ('LM30', 'raw'), ('LM30', 'DLS10')]
METRICS = ['err_post', 'success_1mm_1deg', 'success_10mm_5deg', 'log_rot', 'log_pos']

def get(task, stem, infix, seeds, arm, metric):
    rows = []
    for s in seeds:
        f = F.RES/f'{task}_{task}_{stem}{s}_t2{infix}_eulerx64_{ARMS[arm]}.npz'
        if not f.exists():
            return None
        z = np.load(f)
        rows.append({'log_pos': lambda: np.log(z['pos_err_mm_median']),
                     'log_rot': lambda: np.log(z['rot_err_deg_median'] if 'rot_err_deg_median' in z.files else z['axis_err_deg_median'])}.get(metric, lambda: z[metric])())
    return np.stack(rows)                        # (n_seed, n_pose)

def main():
    rng = np.random.default_rng(0)
    rows = []
    for task in ('fr3_6d', 'fr3_5d'):
        for metric in METRICS:
            part = []
            for label, (stem, infix, seeds) in MODELS.items():
                for a, b in COMPARE:
                    va, vb = (get(task, stem, infix, seeds, x, metric) for x in (a, b))
                    if va is None or vb is None:
                        continue
                    d = va.mean(0) - vb.mean(0)                        # paired per pose (seed-averaged)
                    lo, hi = np.percentile(F.bootstrap_means(d, rng), [2.5, 97.5])
                    try:
                        pw = wilcoxon(d).pvalue
                    except ValueError:                                  # all differences zero
                        pw = 1.0
                    part.append([task, metric, label, f'{a} - {b}', len(va), d.mean(), lo, hi,
                                 F.glrt([va.mean(0)[None], vb.mean(0)[None]]), pw])  # pose = cluster, raw/refined paired
            if part:
                for r, p in zip(part, F.holm([r[8] for r in part])):
                    rows.append(r + [p])
    df = pd.DataFrame(rows, columns='task metric model comparison n_seeds diff ci_lo ci_hi p_glrt p_wilcoxon p_holm'.split())
    F.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(F.OUT/'refine_pairs.csv', index=False)
    pd.set_option('display.width', 200, 'display.max_columns', 20, 'display.float_format', lambda v: f'{v:.4g}')
    print(df[df.metric.isin(['success_1mm_1deg', 'err_post'])].to_string(index=False))

if __name__ == '__main__':
    main()
