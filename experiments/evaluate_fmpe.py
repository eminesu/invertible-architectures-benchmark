"""Score a trained FMPE run with the shared metrics (metrics.evaluate), at one or
more ODE solver settings (the NFE sweep).

    .venv/bin/python experiments/evaluate_fmpe.py kin_fmpe_s0 --solver rk4:8
    .venv/bin/python experiments/evaluate_fmpe.py kin_fmpe_s0 --solver euler:8 midpoint:8 rk4:8 rk4:32

Each --solver entry is method:steps and uses nfe(method, steps) network
evaluations per sample. Writes metrics/results/<benchmark>_<name>_<method>x<steps>.{json,npz};
with --split val (FR3 tasks) the files get a _val suffix, so they never overwrite the test ones;
the json gets the solver, NFE and parameter count added. Inference time is
measured on --device; use cpu to compare with the other models' numbers.

--redraw-nonfinite (off by default): a sample whose ODE diverges to inf/nan is
replaced by a sample from a fresh x(0) draw, and the number of replaced samples is
stored in the json (n_redrawn_nonfinite). Without it a single non-finite sample
stops the evaluation (metrics.evaluate). The redraws are included in the timing.

--latent-scale / --truncate-radius (FR3 Task 2, Gaussian tails): sample x(0) from a scaled or
truncated base Gaussian (models.fmpe.FMPE.sample); the result name gets _ls<scale> / _tr<radius>
before _val. The json also counts finite samples with |x| > 10 (n_abs_gt_10rad), the second
divergence count of experiments/fmpe_tail_divergence.py.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data.toy_data import MODELS
from metrics.evaluate import RESULTS_DIR, evaluate
from models.fmpe import FMPE, count_parameters, nfe

RUNS = os.path.join(os.path.dirname(__file__), 'runs')


def load_run(run, device='cpu'):
    """Rebuild the model of a train_fmpe.py run from its config.json + model.pt."""
    cfg = json.load(open(os.path.join(RUNS, run, 'config.json')))
    problem = MODELS[cfg['problem']]()
    model = FMPE(problem.n_parameters, problem.n_observations, cfg['hidden_resolved'], cfg['blocks'],
                 cfg['activation'], cfg['sigma_min'], cfg['alpha'])
    model.load_state_dict(torch.load(os.path.join(RUNS, run, 'model.pt'), map_location=device))
    return model.to(device).eval(), cfg


def redraw_nonfinite(model, steps, method, counter, max_rounds=100, **sample_kw):
    """sample_fn that replaces non-finite samples by new draws; counter['n'] counts them in the
    latest call (the scored one: metrics.evaluate calls it for warm-up first). sample_kw (e.g. the
    latent settings) apply to the redraws too."""
    def sample_fn(y, n):
        counter['n'] = 0
        x = model.sample(y, n, steps=steps, method=method, **sample_kw)
        y_t = torch.as_tensor(y, dtype=torch.float32, device=x.device)
        for _ in range(max_rounds):
            bad = (~torch.isfinite(x).all(-1)).nonzero()
            if not len(bad):
                return x
            counter['n'] += len(bad)
            for m, k in bad.tolist():
                x[m, k] = model.sample(y_t[m:m + 1], 1, steps=steps, method=method, **sample_kw)[0, 0]
        raise ValueError(f'non-finite samples remain after {max_rounds} redraw rounds')
    return sample_fn


ABS_LIMIT = 10.0  # rad for FR3; the "finite but |x| > 10 rad" count of experiments/fmpe_tail_divergence.py


def count_abs_gt(sample_fn, counter, limit=ABS_LIMIT):
    """Wraps sample_fn; counter['big'] = finite samples with any |x_i| > limit (raw units) in the
    latest call (the scored one, as for redraw_nonfinite)."""
    def wrapped(y, n):
        x = sample_fn(y, n)
        x_t = torch.as_tensor(x)
        counter['big'] = int((torch.isfinite(x_t).all(-1) & (x_t.abs() > limit).any(-1)).sum())
        return x
    return wrapped


def latent_kwargs(latent_scale=1.0, truncate_radius=None):
    """Keyword arguments for FMPE.sample; empty at the defaults, so default runs are unchanged."""
    kw = {}
    if latent_scale != 1.0:
        kw['latent_scale'] = latent_scale
    if truncate_radius is not None:
        kw['truncate_radius'] = truncate_radius
    return kw


def latent_tag(latent_scale=1.0, truncate_radius=None):
    """Result-name suffix of a latent setting: '' at the defaults, else e.g. '_ls0.5' or '_tr4.5'."""
    return (f'_ls{latent_scale:g}' if latent_scale != 1.0 else '') + \
           (f'_tr{truncate_radius:g}' if truncate_radius is not None else '')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run')
    p.add_argument('--solver', nargs='+', default=['rk4:8'], help='method:steps, e.g. rk4:8 (32 NFE)')
    p.add_argument('--name', default=None, help='result name prefix; default: the run name')
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=0, help='seed for the x(0) draws')
    p.add_argument('--split', default='test', choices=['test', 'val'],
                   help="conditions to score: 'test' (reported) or 'val' (model selection, FR3 tasks)")
    p.add_argument('--redraw-nonfinite', action='store_true',
                   help='replace diverged (inf/nan) samples by fresh draws and report how many')
    p.add_argument('--latent-scale', type=float, default=1.0,
                   help='multiply x(0) by this factor (Gaussian-tail setting); result name gets _ls<value>')
    p.add_argument('--truncate-radius', type=float, default=None,
                   help='redraw x(0) with |x(0)| > radius (Gaussian-tail setting); result name gets _tr<value>')
    p.add_argument('--conditions', type=int, default=None, help='first M poses only (smoke tests); default: all')
    p.add_argument('--out', default=str(RESULTS_DIR), help='output folder (default metrics/results)')
    args = p.parse_args()

    model, cfg = load_run(args.run, args.device)
    latent = latent_kwargs(args.latent_scale, args.truncate_radius)
    for spec in args.solver:
        method, steps = spec.split(':')
        steps = int(steps)
        torch.manual_seed(args.seed)
        name = (f'{args.name or args.run}_{method}x{steps}' + latent_tag(args.latent_scale, args.truncate_radius)
                + ('_val' if args.split == 'val' else ''))
        print(f'--- {name}: {nfe(method, steps)} NFE per sample', flush=True)
        counter = {'n': 0, 'big': 0}
        sample_fn = (redraw_nonfinite(model, steps, method, counter, **latent) if args.redraw_nonfinite
                     else lambda y, n: model.sample(y, n, steps=steps, method=method, **latent))
        summary = evaluate(count_abs_gt(sample_fn, counter), cfg['problem'], name=name, split=args.split,
                           n_conditions=args.conditions, out_dir=args.out)
        summary.update(method=method, steps=steps, nfe=nfe(method, steps), n_params=count_parameters(model),
                       device=args.device, split=args.split, evaluation_seed=args.seed,
                       latent_scale=args.latent_scale, truncate_radius=args.truncate_radius,
                       n_abs_gt_10rad=counter['big'])
        if args.redraw_nonfinite:
            summary.update(n_redrawn_nonfinite=counter['n'])
            print(f'    redrawn non-finite samples: {counter["n"]}', flush=True)
        print(f'    finite samples with |x| > {ABS_LIMIT:g}: {counter["big"]}', flush=True)
        (Path(args.out) / f"{cfg['problem']}_{name}.json").write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
