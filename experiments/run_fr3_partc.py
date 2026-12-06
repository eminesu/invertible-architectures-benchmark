"""Part C of the FR3 shared-ground-truth task: three model seeds on fixed training data
(docs/reports/*_fr3-shared-ground-truth-convergence-seeds.md). Cosine schedule (the trainers' default).

    bash scripts/install_fr3_ground_truth.sh && .venv/Scripts/python.exe experiments/run_fr3_partc.py 1

Per pair (model, task) at its Part B chosen length:
  0. seed 0 is the committed Part B run of that length; its training/validation data are rebuilt (no
     training) to record their sha256, and its existing Part B test result is reused;
  1. model seeds 1 and 2 with --data-seed 0, every other setting from the seed-0 config.json (only --seed,
     --data-seed and the run name change); each new config.json is compared with the seed-0 one;
  2. each run is flagged (not retrained) if its lowest val loss is not at the last epoch beyond the Part B
     tolerance (1e-4), or its loss became non-finite or spiked without recovering;
  3. each new seed on test: Euler x 64, eval seed 0, --redraw-nonfinite (cFMPE at its nominal prior).
     Every result must carry the verified test gt_sha256.

One GPU job at a time; before each training run nvidia-smi must show no compute process. Finished steps
are skipped, so the script can be restarted. Writes
metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_pair<N>.json.
"""

import argparse
import json
import subprocess
import sys
import time

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from experiments import train_conditional_fmpe as tc
from experiments import train_fmpe as tf
from experiments.run_fr3_partb_stage2 import (GT_TEST, OUT, PY, RUNS, VAL_TOL, evaluate, flat, gpu_free, load,
                                              result_name, sh, train_stats)

SEEDS = (1, 2)
DATA_SEED = 0
PAIRS = {  # pair: (model label, task, seed-0 run, kind, chosen length)
    1: ('FMPE α = 1, 3M', 'fr3_6d', 'fr3_6d_fmpe_e300_s0', 'fmpe', 300),
    2: ('FMPE α = 1, 3M', 'fr3_5d', 'fr3_5d_fmpe_e300_s0', 'fmpe', 300),
    3: ('FMPE α = 0, 3M', 'fr3_6d', 'fr3_6d_fmpe_a0_e200_s0', 'fmpe', 200),
    4: ('FMPE α = 0, 3M', 'fr3_5d', 'fr3_5d_fmpe_a0_e200_s0', 'fmpe', 200),
    5: ('cFMPE', 'fr3_6d', 'fr3_6d_cfmpe_e300_s0', 'cfmpe', 300),
    6: ('cFMPE', 'fr3_5d', 'fr3_5d_cfmpe_e300_s0', 'cfmpe', 300),
    7: ('FMPE α = 1, 1M', 'fr3_6d', 'fr3_6d_fmpe_p1000000_e300_s0', 'fmpe', 300),
    8: ('FMPE α = 1, 1M', 'fr3_5d', 'fr3_5d_fmpe_p1000000_e300_s0', 'fmpe', 300),
}
ALLOWED_DIFF = {'seed', 'data_seed', 'run_name', 'run'}  # the three that change (run name is two keys in cFMPE)
RECORDED = {'data_sha256'}  # written by the new code (C1); compared separately, not a setting


def seed_name(run0, seed):
    return run0[:-len('_s0')] + f'_s{seed}_d{DATA_SEED}'


def argv_from_config(cfg, dests, seed, name):
    argv = []
    for k in dests:
        if k in ('seed', 'data_seed', 'run_name') or cfg.get(k) is None:
            continue
        argv += ['--' + k.replace('_', '-'), cfg[k]]
    return argv + ['--seed', seed, '--data-seed', DATA_SEED, '--run-name', name]


def seed0_data_sha256(kind, cfg):
    """Rebuild the seed-0 run's data with the new code at its default data seed (no training)."""
    if kind == 'fmpe':
        a = tf.parse_args(['--problem', cfg['problem'], '--n-train', str(cfg['n_train']), '--n-val', str(cfg['n_val']),
                           '--seed', str(cfg['seed'])])
        tr, va = tf.fmpe_data(a.problem, a.n_train, a.n_val, a.data_seed)
    else:
        _, a, _, prior_range = tc.parse_args(['--problem', cfg['problem'], '--n-train', str(cfg['n_train']),
                                              '--n-val', str(cfg['n_val']), '--seed', str(cfg['seed']),
                                              '--nominal-fraction', str(cfg['nominal_fraction'])])
        tr, va = tc.cfmpe_data(a.problem, a.n_train, a.n_val, a.data_seed, prior_range, a.nominal_fraction)
    return {'data_seed': a.data_seed, 'train': tf.array_sha256(*tr), 'val': tf.array_sha256(*va)}


def flags_of(stats, epochs):
    flags = []
    if not stats['losses_finite']:
        flags.append('non-finite loss')
    if stats['train_unrecovered']:
        flags.append('train loss spiked and did not recover (last epoch above 1.01 x lowest)')
    if stats['best_epoch'] != epochs and stats['last_minus_lowest_val'] > VAL_TOL:
        flags.append(f"lowest val loss at epoch {stats['best_epoch']}, not {epochs} "
                     f"(last epoch {stats['last_minus_lowest_val']:.2e} above it, tolerance {VAL_TOL:g})")
    return flags


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('pair', type=int, choices=sorted(PAIRS))
    args = p.parse_args()
    label, task, run0, kind, epochs = PAIRS[args.pair]
    state_path = OUT / f'fr3_shared_ground_truth_convergence_seeds_partc_pair{args.pair}.json'
    state = {'pair': args.pair, 'model': label, 'task': task, 'kind': kind, 'epochs': epochs, 'seeds': []}

    def save_state():
        state_path.write_text(json.dumps(state, indent=2, default=float), encoding='utf-8')

    cfg0 = json.loads((RUNS / run0 / 'config.json').read_text(encoding='utf-8'))
    assert cfg0['epochs'] == epochs and cfg0['seed'] == 0
    data0 = seed0_data_sha256(kind, cfg0)
    print(f'[seed 0] {run0} data {data0}', flush=True)
    t0 = flat(load(result_name(task, kind, run0, 'test')))
    assert t0['gt_sha256'] == GT_TEST[task], f"unverified ground truth {t0['gt_sha256']}"
    stats0 = train_stats(run0)
    state['seeds'].append({'seed': 0, 'data_seed': data0['data_seed'], 'run': run0,
                           'data_sha256': {'train': data0['train'], 'val': data0['val']},
                           'data_identical_to_seed0': True, 'config_diff': {}, 'flags': flags_of(stats0, epochs),
                           'test_result': result_name(task, kind, run0, 'test'), **stats0, **t0})
    save_state()

    dests = (vars(tf.parse_args(['--problem', task])) if kind == 'fmpe'
             else vars(tc.parse_args(['--problem', task])[1]))
    script = 'experiments/train_fmpe.py' if kind == 'fmpe' else 'experiments/train_conditional_fmpe.py'
    for seed in SEEDS:
        run = seed_name(run0, seed)
        row = {'seed': seed, 'data_seed': DATA_SEED, 'run': run}
        if not (RUNS / run / 'model.pt').exists() or not (RUNS / run / 'summary.json').exists():
            if not gpu_free():
                state.update(stopped='GPU not free')
                save_state()
                raise SystemExit('GPU not free')
            try:
                sh([PY, '-u', script] + argv_from_config(cfg0, dests, seed, run))
            except subprocess.CalledProcessError as e:
                row.update(flags=[f'training failed (exit {e.returncode}); not retrained'])
                state['seeds'].append(row)
                save_state()
                print(f'[flag] {run}: {row["flags"]}', flush=True)
                continue
        cfg = json.loads((RUNS / run / 'config.json').read_text(encoding='utf-8'))
        diff = {k: [cfg0.get(k), cfg.get(k)] for k in sorted(set(cfg0) | set(cfg))
                if k not in ALLOWED_DIFF | RECORDED and cfg0.get(k) != cfg.get(k)}
        stats = train_stats(run)
        flags = flags_of(stats, epochs)
        if load(result_name(task, kind, run, 'test')) is None:
            evaluate(kind, run, 'test', 0)
        t = flat(load(result_name(task, kind, run, 'test')))
        assert t['gt_sha256'] == GT_TEST[task], f"unverified ground truth {t['gt_sha256']}"
        row.update(data_sha256=cfg['data_sha256'],
                   data_identical_to_seed0=cfg['data_sha256'] == {'train': data0['train'], 'val': data0['val']},
                   config_diff=diff, flags=flags, test_result=result_name(task, kind, run, 'test'), **stats, **t)
        state['seeds'].append(row)
        save_state()
        print(f'[seed {seed}] {run}: data identical {row["data_identical_to_seed0"]}, config diff {diff}, '
              f'flags {flags}, Err_post {t["err_post_mean"]:.6f}, pos {t["pos_err_mm_median"]:.3f} mm, '
              f'train {stats["train_seconds"]:.0f} s', flush=True)
    state['stopped'] = 'done'
    save_state()
    print(f'[done pair {args.pair}]', time.strftime('%H:%M:%S'), flush=True)


if __name__ == '__main__':
    main()
