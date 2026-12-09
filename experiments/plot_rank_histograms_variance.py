"""Regenerate the SBC rank histograms with their variance printed in every panel.

Overwrites
    metrics/results/calibration_plots/kinematics_rank_histograms.png
    metrics/results/calibration_plots/ballistics_rank_histograms.png
and writes
    metrics/results/calibration_plots/rank_variance_table.csv

Only the kinematics and ballistics benchmarks are used. Anything else in
metrics/results (e.g. the fr3_* runs) is ignored.

Per run:
  rank variance   variance of all ranks of x_true (pooled over conditions and
                  dimensions). Calibrated = 1/12 = 0.0833. Above -> U-shape
                  (over-confident), below -> hump (under-confident).
  variance ratio  median over test conditions of (model posterior variance /
                  ground-truth posterior variance), i.e. the square of the
                  stored spread ratio. Empty if the run has no ground-truth
                  spread saved.
  chi2 p          chi-square test of the 20 bin counts against uniform. The
                  panel title is red if p < 0.01, otherwise green. Ranks of the
                  different dimensions are pooled, so treat p as approximate.

The grey band is the 95% range one bin is expected to fall in if the ranks were
exactly uniform (pure sampling noise for N pooled ranks).

Usage (from the repo root):
    python plot_rank_histograms_variance.py
    python plot_rank_histograms_variance.py --results-dir metrics/results --out-dir some/other/dir
"""
import argparse
import csv
import glob
import os
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import chisquare

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BENCHMARKS = ('kinematics', 'ballistics')
N_BINS = 20
IDEAL_RANK_VAR = 1.0 / 12.0
P_RED = 0.01


def load_runs(results_dir, bench):
    """{run_name: dict(ranks=..., log_spread_ratio=... or None)} for one benchmark."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(results_dir, f'{bench}_*_calibration.npz'))):
        name = os.path.basename(f)[len(bench) + 1:-len('_calibration.npz')]
        d = np.load(f)
        runs[name] = {'ranks': d['ranks'].ravel(),
                      'log_spread_ratio': d['log_spread_ratio'] if 'log_spread_ratio' in d.files else None}
    return runs


def summarise(run):
    r = run['ranks']
    counts, _ = np.histogram(r, bins=N_BINS, range=(0, 1))
    lsr = run['log_spread_ratio']
    return {'n_ranks': len(r),
            'rank_variance': float(r.var(ddof=1)),
            'variance_ratio': float(np.exp(2 * np.median(lsr))) if lsr is not None else None,
            'chi2_p': float(chisquare(counts).pvalue),
            'max_bin': float(counts.max() / counts.mean()),
            'min_bin': float(counts.min() / counts.mean())}


def plot_bench(bench, runs, out_path):
    names = sorted(runs)
    stats = {n: summarise(runs[n]) for n in names}
    ncols = min(4, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.7 * nrows), squeeze=False)
    for a in axes.ravel():
        a.axis('off')
    for a, n in zip(axes.ravel(), names):
        s = stats[n]
        a.axis('on')
        # 95% band for one bin under exact uniformity (density units, ideal = 1)
        p = 1.0 / N_BINS
        half = 1.96 * np.sqrt((1 - p) / (s['n_ranks'] * p))
        a.axhspan(1 - half, 1 + half, color='tab:green', alpha=0.15, lw=0)
        a.hist(runs[n]['ranks'], bins=N_BINS, range=(0, 1), density=True, color='gray')
        a.axhline(1, color='k', ls='--', lw=0.8)
        vr = '' if s['variance_ratio'] is None else f"   var ratio vs GT {s['variance_ratio']:.2f}"
        a.set_title(f"{n}\nrank var {s['rank_variance']:.4f}{vr}", fontsize=7,
                    color='tab:red' if s['chi2_p'] < P_RED else 'tab:green')
        a.tick_params(labelsize=6)
    fig.suptitle(f'{bench}: rank of x_true among posterior samples   '
                 f'(ideal rank variance {IDEAL_RANK_VAR:.4f}; >: U-shape / over-confident, <: hump / under-confident;  '
                 f'green band = 95% noise range per bin; red title = chi2 p < {P_RED})', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default='metrics/results')
    ap.add_argument('--out-dir', default=None, help='default: <results-dir>/calibration_plots')
    args = ap.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.results_dir) / 'calibration_plots'
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for bench in BENCHMARKS:
        runs = load_runs(args.results_dir, bench)
        if not runs:
            print(f'{bench}: no *_calibration.npz found in {args.results_dir}, skipped')
            continue
        path = out_dir / f'{bench}_rank_histograms.png'
        stats = plot_bench(bench, runs, path)
        print(f'wrote {path}  ({len(runs)} runs)')
        for n, s in stats.items():
            rows.append({'benchmark': bench, 'model': n, **s})

    csv_path = out_dir / 'rank_variance_table.csv'
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['benchmark', 'model', 'n_ranks', 'rank_variance', 'variance_ratio',
                                           'chi2_p', 'max_bin', 'min_bin'])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'wrote {csv_path}')


if __name__ == '__main__':
    main()
