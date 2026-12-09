"""FR3 Task 2, Part 3c: post-hoc refinement of a model's samples (robot_ik/refine.py), scored with the
shared metrics. The model is not changed.

    .venv/Scripts/python.exe experiments/refine_fr3_task2.py fr3_6d_fmpe_e300_s0 --split val \
        --steps 1 2 3 5 10 --damping 1e-3 1e-2 1e-1 --reference fr3_6d_fr3_6d_fmpe_e300_s0_t2_eulerx64_val

The samples are drawn once, exactly as experiments/evaluate_fmpe.py (FMPE) or
experiments/evaluate_conditional_fmpe.py (cFMPE, nominal prior, --chunk 8192, 4 threads) draw them in Task 2:
same solver, evaluation seed, warm-up calls and redraw of non-finite samples. So the unrefined samples are
the ones of the Part 1 / Part 3b result named by --reference, and the script records how far its own raw
scores are from that file. From these samples it scores:

    _raw                  the samples as drawn (the paired "before" of every variant)
    _clamp                every joint clamped into its limits (with --steps)
    _dls<k>_lam<damping>  k damped-least-squares steps from the clamped samples, clamping after each step
    _lm<k>_lam<damping>   k iterations of the limit-aware Levenberg-Marquardt (Part 3d; --lm-steps), starting
                          at that damping

as metrics/results/<task>_<run>_t2[_width...]_<method>x<steps><variant>[_val].{json,npz}. The json adds the
refinement, its compute time (refine_seconds, per 10^6 samples in the analysis via inference_seconds =
sampling + refinement) and the sampling time; the npz adds the per-pose success fractions.
--keep-existing never rewrites a result that is already there: an existing variant is skipped, and if the raw
result is there the raw samples are not scored again; the check against --reference then compares only the
per-pose median position errors and the success rate (quick_raw_check), which match exactly if the samples do.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from metrics.benchmarks import load_test_conditions
from metrics.evaluate import RESULTS_DIR, evaluate, timed_sampling
from models.fmpe import count_parameters, nfe
from robot_ik import refine as F
from robot_ik.metrics import SUCCESS, joint_limit_violations, pose_errors

TAG = 't2'
CFMPE_CHUNK, CFMPE_THREADS = 8192, 4
WORKERS = 6  # processes for the per-pose MMD


def mmd_both(a, b):
    """(unbiased, biased) MMD^2 of metrics.mmd.mmd from one set of kernel matrices: the same operations in the
    same order as mmd(a, b) and mmd(a, b, unbiased=False), so the same floating-point results."""
    from metrics.mmd import imq_kernel, sq_dists
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, m = len(a), len(b)
    k_aa = imq_kernel(sq_dists(a, a))
    k_bb = imq_kernel(sq_dists(b, b))
    k_ab = imq_kernel(sq_dists(a, b))
    cross = 2.0 * k_ab.mean()
    unbiased = float((k_aa.sum() - np.trace(k_aa)) / (n * (n - 1)) + (k_bb.sum() - np.trace(k_bb)) / (m * (m - 1))
                     - cross)
    biased = float(k_aa.mean() + k_bb.mean() - cross)
    return unbiased, biased


def _mmd_both_pair(pair):
    return mmd_both(*pair)


class ParallelErrPost:
    """Stands in for metrics.evaluate.err_post: the same per-pose values and mean, computed on a process pool,
    with both estimators from one pass. metrics.evaluate.evaluate asks for the unbiased and then the biased
    value of the same samples; the second call is served from the first."""

    def __init__(self, pool):
        self.pool, self._last = pool, None

    def reset(self):
        """Forget the cached values; called before every evaluate()."""
        self._last = None

    def __call__(self, model_samples, gt_samples, unbiased=True):
        key = (id(model_samples), id(gt_samples), np.shape(model_samples), len(gt_samples))
        if self._last is None or self._last[0] != key:
            both = np.array(list(self.pool.map(_mmd_both_pair, zip(model_samples, gt_samples), chunksize=8)))
            self._last = (key, both)
        per_y = self._last[1][:, 0 if unbiased else 1]
        return per_y, float(np.nanmean(per_y))


def variant_tag(steps=None, damping=None, raw=False, kind='dls'):
    if raw:
        return '_raw'
    if steps is None:
        return '_clamp'
    return f'_{kind}{int(steps)}_lam{damping:g}'


def stem(problem, name, method, steps, variant, split):
    return f'{problem}_{name}_{method}x{steps}{variant}' + ('_val' if split == 'val' else '')


def build_sampler(run, device, method, steps, counter):
    """(sample_fn, problem, result-name prefix, n_params), drawing as the Task 2 evaluation scripts do."""
    from experiments.evaluate_fmpe import count_abs_gt, redraw_nonfinite
    if '_cfmpe_' in run:
        from experiments.evaluate_conditional_fmpe import load_run
        from experiments.fr3_fif_cfmpe_adapters import PRIOR_SPECS, prior_tag
        torch.set_num_threads(CFMPE_THREADS)
        model, cfg = load_run(run, device)
        c = list(PRIOR_SPECS[cfg['problem']]['default'])
        bound = SimpleNamespace(sample=lambda y, n, **kw: model.sample(y, c, n, chunk=CFMPE_CHUNK, **kw))
        name = f'{run}_{TAG}_{prior_tag(cfg["problem"], c)}'
    else:
        from experiments.evaluate_fmpe import load_run
        model, cfg = load_run(run, device)
        bound = model
        name = f'{run}_{TAG}'
    return (count_abs_gt(redraw_nonfinite(bound, steps, method, counter), counter), cfg['problem'], name,
            count_parameters(model))


def success_per_pose(task, x, y_star):
    pos, ang = pose_errors(task, x, y_star)
    inside = ~joint_limit_violations(x)
    return {f'success_{k}': ((pos <= mm) & (ang <= deg) & inside).mean(axis=1) for k, (mm, deg) in SUCCESS.items()}


def score(x, problem, name, split, out_dir, extra):
    """Scores the samples x with metrics.evaluate (which then times only a replay of x; the times are set from
    `extra`), adds the per-pose success fractions to the npz and the extra fields to the json."""
    M = len(x)

    def replay(y, n):
        assert n == x.shape[1]
        return x if len(y) == M else x[:len(y)]

    import metrics.evaluate as E
    if isinstance(E.err_post, ParallelErrPost):
        E.err_post.reset()
    summary = evaluate(replay, problem, name=name, split=split, out_dir=out_dir, verbose=False)
    task = problem.split('_')[1]
    y_star = load_test_conditions(problem, split)[0] if split == 'val' else load_test_conditions(problem)[0]
    npz = Path(out_dir) / f'{problem}_{name}.npz'
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    np.savez(npz, **arrays, **success_per_pose(task, x, y_star))
    summary.update(extra)
    summary['n_abs_gt_10rad'] = int((np.abs(x) > 10).any(-1).sum())
    (Path(out_dir) / f'{problem}_{name}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def raw_check(raw_summary, raw_npz, reference, out_dir):
    """How far the raw scores are from the reference result (the same draws scored before)."""
    js, npz = Path(out_dir) / f'{reference}.json', Path(out_dir) / f'{reference}.npz'
    if not js.exists():
        return {'reference': reference, 'found': False}
    ref = json.loads(js.read_text(encoding='utf-8'))
    with np.load(npz) as a, np.load(raw_npz) as b:
        d = float(np.abs(a['err_post'] - b['err_post']).max())
        dpos = float(np.abs(a['pos_err_mm_median'] - b['pos_err_mm_median']).max())
    return {'reference': reference, 'found': True, 'max_abs_diff_err_post_per_pose': d,
            'max_abs_diff_pos_median_per_pose_mm': dpos,
            'diff_success_1mm_1deg': raw_summary['success_rate']['1mm_1deg'] - ref['success_rate']['1mm_1deg'],
            'diff_err_post_mean': raw_summary['err_post']['mean'] - ref['err_post']['mean']}


def quick_raw_check(task, x, y_star, reference, out_dir):
    """raw_check without scoring Err_post: the per-pose median position error and the success rate of the
    samples x against the reference result (computed as metrics.evaluate computes them)."""
    js, npz = Path(out_dir) / f'{reference}.json', Path(out_dir) / f'{reference}.npz'
    if not js.exists():
        return {'reference': reference, 'found': False}
    pos, _ = pose_errors(task, x, y_star)
    with np.load(npz) as a:
        dpos = float(np.abs(a['pos_err_mm_median'] - np.median(pos, axis=1)).max())
    ref = json.loads(js.read_text(encoding='utf-8'))
    succ = float(success_per_pose(task, x, y_star)['success_1mm_1deg'].mean())
    return {'reference': reference, 'found': True, 'kind': 'quick: raw samples not scored again',
            'max_abs_diff_pos_median_per_pose_mm': dpos,
            'diff_success_1mm_1deg': succ - ref['success_rate']['1mm_1deg']}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run')
    p.add_argument('--split', choices=('val', 'test'), default='test')
    p.add_argument('--solver', default='euler:64')
    p.add_argument('--steps', type=int, nargs='*', default=[], help='DLS step counts to score')
    p.add_argument('--damping', type=float, nargs='*', default=[], help='DLS damping values to score')
    p.add_argument('--lm-steps', type=int, nargs='*', default=[], help='LM iteration counts to score (Part 3d)')
    p.add_argument('--lm-damping', type=float, default=0.1, help='LM starting damping')
    p.add_argument('--keep-existing', action='store_true', help='never rewrite a result that is already there')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0, help='seed for the x(0) draws (Task 2: 0)')
    p.add_argument('--reference', default=None, help='result stem of the same draws scored before (raw check)')
    p.add_argument('--chunk', type=int, default=200_000, help='DLS batch size')
    p.add_argument('--workers', type=int, default=WORKERS, help='processes for Err_post (1: metrics.evaluate as is)')
    p.add_argument('--out', default=str(RESULTS_DIR))
    args = p.parse_args(argv)
    if bool(args.steps) != bool(args.damping):
        p.error('--steps and --damping go together')
    if min(args.steps + args.lm_steps, default=1) < 1 or min(args.damping, default=0) < 0 or args.lm_damping <= 0:
        p.error('--steps and --lm-steps must be >= 1, --damping >= 0, --lm-damping > 0')
    if not args.steps and not args.lm_steps:
        p.error('nothing to score: give --steps/--damping and/or --lm-steps')
    method, n_steps = args.solver.split(':')
    n_steps = int(n_steps)
    val = '_val' if args.split == 'val' else ''

    def exists(variant):
        return args.keep_existing and (Path(args.out) / f'{problem}_{name}_{method}x{n_steps}{variant}{val}.json').exists()

    import metrics.evaluate as E
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    if pool is not None:
        E.err_post = ParallelErrPost(pool)  # same values as metrics.evaluate.err_post (tests/test_fr3_task2.py)

    counter = {'n': 0, 'big': 0}
    sample_fn, problem, name, n_params = build_sampler(args.run, args.device, method, n_steps, counter)
    task = problem.split('_')[1]
    y_star = load_test_conditions(problem, args.split)[0] if args.split == 'val' else load_test_conditions(problem)[0]
    torch.manual_seed(args.seed)
    t0 = time.time()
    x, sampling_seconds = timed_sampling(sample_fn, y_star, 1000)
    print(f'{args.run}: {x.shape[0]} poses x {x.shape[1]} samples drawn in {sampling_seconds:.0f} s '
          f'(redrawn non-finite: {counter["n"]})', flush=True)

    common = {'method': method, 'steps': n_steps, 'nfe': nfe(method, n_steps), 'n_params': n_params,
              'device': args.device, 'split': args.split, 'evaluation_seed': args.seed,
              'n_redrawn_nonfinite': counter['n'], 'sampling_seconds': sampling_seconds, 'run': args.run}
    raw_name = name + f'_{method}x{n_steps}' + variant_tag(raw=True) + val
    if exists(variant_tag(raw=True)):  # the raw samples were scored before: check them only
        if args.reference:
            check = quick_raw_check(task, x, y_star, args.reference, args.out)
            common['raw_check'] = check
            print(f'  raw vs {args.reference}: {check}', flush=True)
        print('  raw: result already there, not rewritten', flush=True)
    else:
        s = score(x, problem, raw_name, args.split, args.out,
                  {**common, 'refinement': None, 'refine_seconds': 0.0, 'inference_seconds': sampling_seconds})
        if args.reference:
            check = raw_check(s, Path(args.out) / f'{problem}_{raw_name}.npz', args.reference, args.out)
            s['raw_check'] = check
            (Path(args.out) / f'{problem}_{raw_name}.json').write_text(json.dumps(s, indent=2), encoding='utf-8')
            print(f'  raw vs {args.reference}: {check}', flush=True)
        print(f'  raw: success 1mm/1deg {s["success_rate"]["1mm_1deg"]:.4f}, Err_post {s["err_post"]["mean"]:.5f}',
              flush=True)

    for i, damping in enumerate(args.damping):
        refined, seconds = F.dls(task, x, y_star, [0, *args.steps], damping, device=args.device, chunk=args.chunk)
        if i == 0 and not exists(variant_tag()):  # step 0 is the clamped samples, the same for every damping
            v = variant_tag()
            s = score(refined[0], problem, name + f'_{method}x{n_steps}{v}{val}',
                      args.split, args.out,
                      {**common, 'refinement': {'kind': 'clamp'}, 'refine_seconds': seconds[0],
                       'inference_seconds': sampling_seconds + seconds[0]})
            print(f'  clamp: success 1mm/1deg {s["success_rate"]["1mm_1deg"]:.4f}, '
                  f'10mm/5deg {s["success_rate"]["10mm_5deg"]:.4f}', flush=True)
        for k in args.steps:
            v = variant_tag(k, damping)
            if exists(v):
                print(f'  dls k={k} lam={damping:g}: already there, not rewritten', flush=True)
                continue
            s = score(refined[k], problem, name + f'_{method}x{n_steps}{v}{val}',
                      args.split, args.out,
                      {**common, 'refinement': {'kind': 'dls', 'steps': k, 'damping': damping, 'w_pos': F.W_POS,
                                                'joints': 'all 7' if task == '6d' else '1-6 (7 is the free roll)',
                                                'clamped': 'before and after every step', 'dtype': 'float64'},
                       'refine_seconds': seconds[k], 'inference_seconds': sampling_seconds + seconds[k]})
            print(f'  dls k={k} lam={damping:g}: success 1mm/1deg {s["success_rate"]["1mm_1deg"]:.4f}, '
                  f'10mm/5deg {s["success_rate"]["10mm_5deg"]:.4f}, Err_post {s["err_post"]["mean"]:.5f}, '
                  f'{seconds[k]:.1f} s', flush=True)
    if args.lm_steps:
        lam0 = args.lm_damping
        refined, seconds, rate = F.lm(task, x, y_star, args.lm_steps, lam0, device=args.device, chunk=args.chunk)
        for k in args.lm_steps:
            v = variant_tag(k, lam0, kind='lm')
            if exists(v):
                print(f'  lm k={k} lam0={lam0:g}: already there, not rewritten', flush=True)
                continue
            s = score(refined[k], problem, name + f'_{method}x{n_steps}{v}{val}', args.split, args.out,
                      {**common, 'refinement': {'kind': 'lm', 'iterations': k, 'damping_start': lam0,
                                                'damping_down': 3.0, 'damping_up': 4.0, 'damping_range': [1e-4, 10.0],
                                                'accept': 'only if the weighted error falls',
                                                'frozen': 'joints at a limit whose step points out of it',
                                                'accepted_fraction': rate[k], 'w_pos': F.W_POS,
                                                'joints': 'all 7' if task == '6d' else '1-6 (7 is the free roll)',
                                                'clamped': 'before and after every step', 'dtype': 'float64'},
                       'refine_seconds': seconds[k], 'inference_seconds': sampling_seconds + seconds[k]})
            print(f'  lm k={k} lam0={lam0:g}: success 1mm/1deg {s["success_rate"]["1mm_1deg"]:.4f}, '
                  f'10mm/5deg {s["success_rate"]["10mm_5deg"]:.4f}, Err_post {s["err_post"]["mean"]:.5f}, '
                  f'{seconds[k]:.1f} s, accepted {rate[k]:.3f}', flush=True)
    if pool is not None:
        pool.shutdown()
    print(f'{args.run}: done in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
