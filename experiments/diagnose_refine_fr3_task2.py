"""FR3 Task 2, Part 3d (b): why do some samples still miss 1 mm / 1 deg after the chosen DLS?

    .venv/Scripts/python.exe experiments/diagnose_refine_fr3_task2.py fr3_6d_fmpe_e300_s0 --split val \
        --steps 10 --more 30 --damping 0.1 --lm-steps 30 --out metrics/analysis/fr3_task2_part3d_diagnosis_fr3_6d.json

Draws the samples exactly as experiments/refine_fr3_task2.py does (same solver, evaluation seed, warm-up
calls and redraws), refines them with DLS (--steps, --damping; the Part 3c choice) and puts every sample
that still misses 1 mm / 1 deg (or the joint limits) in the first class that applies
(docs/reports/2026-12-06_fr3-task2-sampling.md, Part 3d):

    0 needs more steps          --more DLS steps in all (same damping, clamped) bring it within 1 mm / 1 deg
    1 solution beyond a limit   --more DLS steps without any clamping, from the raw sample, reach 1 mm / 1 deg
    2 stuck at a limit          a refined joint sits at its limit
    3 stuck elsewhere           none of these

It also reports, for missed and for successful samples, the smallest singular value of the weighted
Jacobian at the refined joints and where the raw samples started, and how many misses of each class the
limit-aware LM (--lm-steps iterations) fixes. Writes one json; scores nothing else.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from metrics.benchmarks import load_test_conditions
from metrics.evaluate import timed_sampling
from robot_ik import kinematics as K
from robot_ik import refine as F
from robot_ik.metrics import joint_limit_violations, pose_errors

CLASSES = ('needs more steps', 'solution beyond a limit', 'stuck at a limit', 'stuck elsewhere')


def hit(task, x, y_star, mm=1.0, deg=1.0, limits=True):
    """(M, n) bool: within mm / deg of the target (and inside the joint limits, unless limits=False)."""
    pos, ang = pose_errors(task, x, y_star)
    ok = (pos <= mm) & (ang <= deg)
    return ok & ~joint_limit_violations(x) if limits else ok


def classify(miss, more_steps, unclamped_hit, at_lim):
    """Class index (0-3, CLASSES) of every missed sample, the first that applies; -1 where miss is False."""
    cls = np.full(miss.shape, -1)
    rest = miss.copy()
    for i, flag in enumerate((more_steps, unclamped_hit, at_lim)):
        cls[rest & flag] = i
        rest &= ~flag
    cls[rest] = len(CLASSES) - 1
    return cls


def smallest_singular_value(task, q, y, device, chunk=100_000):
    """Smallest singular value of the weighted Jacobian of the refined joints at q (N, 7), for y (N, dim_y)."""
    out = []
    for s in range(0, len(q), chunk):
        Jw, _ = F.weighted_system(task, q[s:s + chunk], y[s:s + chunk], device=device)
        out.append(np.linalg.svd(Jw, compute_uv=False)[:, -1])
    return np.concatenate(out)


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return None
    return {'n': int(v.size), 'median': float(np.median(v)), 'p10': float(np.quantile(v, 0.1)),
            'frac_below_0.01': float((v < 0.01).mean()), 'frac_below_0.1': float((v < 0.1).mean())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run')
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--solver', default='euler:64')
    p.add_argument('--steps', type=int, default=10, help='the reference DLS steps')
    p.add_argument('--more', type=int, default=30, help='DLS steps in all for "needs more steps"')
    p.add_argument('--damping', type=float, default=0.1)
    p.add_argument('--lm-steps', type=int, default=30)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True, help='json file to write')
    args = p.parse_args(argv)
    from experiments.refine_fr3_task2 import build_sampler

    t0 = time.time()
    method, n_steps = args.solver.split(':')
    counter = {'n': 0, 'big': 0}
    sample_fn, problem, name, _ = build_sampler(args.run, args.device, method, int(n_steps), counter)
    task = problem.split('_')[1]
    y_star = load_test_conditions(problem, args.split)[0] if args.split == 'val' else load_test_conditions(problem)[0]
    torch.manual_seed(args.seed)
    x, _ = timed_sampling(sample_fn, y_star, 1000)
    M, n, _ = x.shape
    print(f'{args.run}: {M} poses x {n} samples drawn (redrawn non-finite: {counter["n"]})', flush=True)

    dls, _ = F.dls(task, x, y_star, [args.steps, args.more], args.damping, device=args.device)
    free, _ = F.dls(task, x, y_star, [args.more], args.damping, device=args.device, clamped=False)
    lm, _, rate = F.lm(task, x, y_star, [args.lm_steps], args.damping, device=args.device)
    ref = dls[args.steps]
    h_ref = hit(task, ref, y_star)
    miss = ~h_ref
    h_more = hit(task, dls[args.more], y_star)
    free_pose = hit(task, free[args.more], y_star, limits=False)
    free_outside = joint_limit_violations(free[args.more])
    at_lim = F.at_limit(task, ref)
    cls = classify(miss, h_more, free_pose, at_lim)
    h_lm = hit(task, lm[args.lm_steps], y_star)
    raw_near = hit(task, x, y_star, 10.0, 5.0, limits=False)
    raw_inside = ~joint_limit_violations(x)
    smin = smallest_singular_value(task, ref.reshape(-1, 7), np.repeat(y_star, n, axis=0), args.device).reshape(M, n)

    nj = F.n_refined(task)
    lo, hi = K.joint_limits()
    total, n_miss = M * n, int(miss.sum())
    classes = []
    for i, label in enumerate(CLASSES):
        c = cls == i
        entry = {'class': label, 'n': int(c.sum()), 'frac_of_misses': float(c.sum() / max(n_miss, 1)),
                 'frac_of_samples': float(c.sum() / total), 'fixed_by_lm': int((c & h_lm).sum())}
        if i == 1:
            entry['n_ending_outside_the_limits'] = int((c & free_outside).sum())
        classes.append(entry)
    q_miss = ref[miss][:, :nj]
    summary = {
        'run': args.run, 'problem': problem, 'split': args.split, 'solver': args.solver, 'evaluation_seed': args.seed,
        'reference': {'kind': 'dls', 'steps': args.steps, 'damping': args.damping},
        'more_steps': args.more, 'lm_iterations': args.lm_steps, 'lm_accepted_fraction': rate[args.lm_steps],
        'n_samples': total, 'n_redrawn_nonfinite': counter['n'],
        'success_1mm_1deg': {'raw': float(hit(task, x, y_star).mean()), f'dls{args.steps}': float(h_ref.mean()),
                             f'dls{args.more}': float(h_more.mean()), f'lm{args.lm_steps}': float(h_lm.mean())},
        'n_miss': n_miss, 'miss_fraction': n_miss / total,
        'classes': classes,
        'lm_fixes': int((miss & h_lm).sum()), 'lm_breaks': int((h_ref & ~h_lm).sum()),
        'misses_at_limit_per_joint': {
            f'joint {j + 1}': {'lower': int((q_miss[:, j] <= lo[j]).sum()), 'upper': int((q_miss[:, j] >= hi[j]).sum())}
            for j in range(nj)},
        'smallest_singular_value': {'misses': stats(smin[miss]), 'successes': stats(smin[h_ref])},
        'raw_start': {
            'misses': {'within_10mm_5deg': float(raw_near[miss].mean()) if n_miss else None,
                       'inside_limits': float(raw_inside[miss].mean()) if n_miss else None},
            'successes': {'within_10mm_5deg': float(raw_near[h_ref].mean()),
                          'inside_limits': float(raw_inside[h_ref].mean())}},
        'misses_per_pose': {'median': float(np.median(miss.mean(1))), 'max': float(miss.mean(1).max()),
                            'poses_with_any': int((miss.sum(1) > 0).sum()), 'n_poses': M},
        'seconds': time.time() - t0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('success_1mm_1deg', 'n_miss', 'classes', 'lm_fixes', 'lm_breaks')},
                     indent=1), flush=True)
    print(f'{args.run}: diagnosis done in {summary["seconds"]:.0f} s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
