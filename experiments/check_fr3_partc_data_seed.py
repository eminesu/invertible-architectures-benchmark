"""FR3 Part C, C2: check that --data-seed leaves the default data unchanged.

For four committed seed-0 runs, rebuild the training and validation data (no training):
  (a) with the new code, without --data-seed,
  (b) with the new code, with --data-seed 0,
  (c) with the call the scripts made before --data-seed existed
      (seed 10000 + seed / 20000 + seed, the same data functions).
All sha256 must be identical. As evidence that this is the data the runs trained on, the
normalization buffers (x/y mean and std) in each run's model.pt are recomputed from the
rebuilt training data and compared.

    .venv/Scripts/python.exe experiments/check_fr3_partc_data_seed.py
writes metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_c2_data_check.json
"""

import json
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from data.toy_data import MODELS, make_dataset
from experiments import train_conditional_fmpe as tc
from experiments import train_fmpe as tf
from experiments.fr3_fif_cfmpe_adapters import conditional_model_class, make_conditional_dataset
from models.fmpe import FMPE

RUNS = ['fr3_6d_fmpe_e300_s0', 'fr3_5d_fmpe_e300_s0', 'fr3_6d_cfmpe_e300_s0', 'fr3_5d_cfmpe_e300_s0']
OUT = os.path.join(ROOT, 'metrics', 'analysis', 'fr3_shared_ground_truth_convergence_seeds_partc_c2_data_check.json')


def argv_from_config(cfg, dests):
    argv = []
    for k in dests:
        if k in ('data_seed', 'device', 'run_name') or cfg.get(k) is None:
            continue
        argv += ['--' + k.replace('_', '-'), str(cfg[k])]
    return argv


def check(run):
    cfg = json.load(open(os.path.join(tf.RUNS, run, 'config.json')))
    cfmpe = cfg.get('method') == 'CFMPE'
    if cfmpe:
        dests = vars(tc.parse_args(['--problem', cfg['problem']])[1])
        parsed = {}
        for name, extra in (('no --data-seed', []), ('--data-seed 0', ['--data-seed', '0'])):
            _, a, _, prior_range = tc.parse_args(argv_from_config(cfg, dests) + extra)
            parsed[name] = (a, tc.cfmpe_data(a.problem, a.n_train, a.n_val, a.data_seed, prior_range, a.nominal_fraction))
        # The call before --data-seed: make_conditional_dataset(..., 10_000 + seed, ...) / 20_000 + seed.
        old = (make_conditional_dataset(a.problem, a.n_train, 10_000 + cfg['seed'], prior_range, a.nominal_fraction),
               make_conditional_dataset(a.problem, a.n_val, 20_000 + cfg['seed'], prior_range, a.nominal_fraction))
    else:
        dests = vars(tf.parse_args(['--problem', cfg['problem']]))
        parsed = {}
        for name, extra in (('no --data-seed', []), ('--data-seed 0', ['--data-seed', '0'])):
            a = tf.parse_args(argv_from_config(cfg, dests) + extra)
            parsed[name] = (a, tf.fmpe_data(a.problem, a.n_train, a.n_val, a.data_seed))
        old = (make_dataset(a.problem, a.n_train, seed=10_000 + cfg['seed']),
               make_dataset(a.problem, a.n_val, seed=20_000 + cfg['seed']))
    builds = {name: {'data_seed': a.data_seed, 'model_seed': a.seed,
                     'train': tf.array_sha256(*d[0]), 'val': tf.array_sha256(*d[1])}
              for name, (a, d) in parsed.items()}
    builds['before --data-seed'] = {'data_seed': None, 'model_seed': cfg['seed'],
                                    'train': tf.array_sha256(*old[0]), 'val': tf.array_sha256(*old[1])}
    identical = len({(b['train'], b['val']) for b in builds.values()}) == 1

    # Normalization buffers of the committed model vs the rebuilt training data.
    problem = MODELS[cfg['problem']]()
    train = [torch.from_numpy(x) for x in old[0]]
    if cfmpe:
        model = conditional_model_class(cfg['problem'])(problem.n_parameters, problem.n_observations,
                                                        cfg['hidden_resolved'], cfg['blocks'], cfg['activation'],
                                                        cfg['sigma_min'], cfg['alpha'], len(cfg['prior_names']))
    else:
        model = FMPE(problem.n_parameters, problem.n_observations, cfg['hidden_resolved'], cfg['blocks'],
                     cfg['activation'], cfg['sigma_min'], cfg['alpha'])
    model.set_normalization(*train)
    saved = torch.load(os.path.join(tf.RUNS, run, 'model.pt'), map_location='cpu')
    keys = ['x_mean', 'x_std', 'y_mean', 'y_std']
    diff = {k: float((model.state_dict()[k] - saved[k]).abs().max()) for k in keys}
    return {'run': run, 'builds': builds, 'all_identical': identical,
            'normalization_max_abs_diff_vs_model_pt': diff,
            'normalization_exact': all(v == 0 for v in diff.values())}


def main():
    rows = []
    for run in RUNS:
        r = check(run)
        rows.append(r)
        print(run, 'identical:', r['all_identical'], '| train', r['builds']['no --data-seed']['train'][:12],
              'val', r['builds']['no --data-seed']['val'][:12], '| normalization exact:', r['normalization_exact'],
              r['normalization_max_abs_diff_vs_model_pt'], flush=True)
    json.dump({'runs': rows, 'all_identical': all(r['all_identical'] for r in rows)}, open(OUT, 'w'), indent=2)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
