"""Part D of the FR3 shared-ground-truth task: FMPE alpha = 1 at a 10M parameter budget, 300 epochs
(docs/reports/*_fr3-shared-ground-truth-convergence-seeds.md). Cosine schedule (the trainer's default).

    bash scripts/install_fr3_ground_truth.sh && .venv/Scripts/python.exe experiments/run_fr3_partd.py fr3_6d
    bash scripts/install_fr3_ground_truth.sh && .venv/Scripts/python.exe experiments/run_fr3_partd.py fr3_6d --method cfmpe

FMPE (D2/D3): fr3_<task>_fmpe_p10000000_e300_s0 against the 3M fr3_<task>_fmpe_e300_s0. cFMPE (D4):
fr3_<task>_cfmpe_p10000000_e300_s0 against the 3M fr3_<task>_cfmpe_e300_s0, scored at its nominal prior.

  1. trains fr3_<task>_fmpe_p10000000_e300_s0 with --param-budget 10000000 --seed 0 --data-seed 0; every other
     setting from the 3M seed-0 run's config.json. The new config.json is compared with the 3M one, and its
     data sha256 with the 3M seed-0 data hash recorded in Part C (table 14);
  2. scores it on validation and on test: Euler x 64, eval seed 0, --redraw-nonfinite. Every result must
     carry the verified gt_sha256;
  3. records the training stats and flags (lowest val loss not at the last epoch beyond 1e-4, non-finite
     loss, a spike that did not recover).

The 3M runs are only read. One GPU job at a time; nvidia-smi must show no compute process before training.
Finished steps are skipped. Writes metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partd_<task>.json.
"""

import argparse
import json
import sys
import time

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from experiments import train_conditional_fmpe as tc  # noqa: E402
from experiments import train_fmpe as tf  # noqa: E402
from experiments.run_fr3_partb_stage2 import (GT_TEST, GT_VAL, OUT, PY, RUNS, evaluate, flat, gpu_free, load,  # noqa: E402
                                              result_name, sh, train_stats)
from experiments.run_fr3_partc import flags_of  # noqa: E402

BUDGET = 10_000_000
EPOCHS = 300
REF = {  # (method, task): 3M seed 0 run, Part C pair
    ('fmpe', 'fr3_6d'): ('fr3_6d_fmpe_e300_s0', 1), ('fmpe', 'fr3_5d'): ('fr3_5d_fmpe_e300_s0', 2),
    ('cfmpe', 'fr3_6d'): ('fr3_6d_cfmpe_e300_s0', 5), ('cfmpe', 'fr3_5d'): ('fr3_5d_cfmpe_e300_s0', 6)}
EXPECTED_DIFF = {'param_budget', 'hidden_resolved', 'n_params', 'run_name', 'run'}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('task', choices=['fr3_6d', 'fr3_5d'])
    p.add_argument('--method', choices=['fmpe', 'cfmpe'], default='fmpe')
    a = p.parse_args()
    task, kind = a.task, a.method
    ref, pair = REF[(kind, task)]
    run = f'{task}_{kind}_p{BUDGET}_e{EPOCHS}_s0'
    state_path = OUT / ('fr3_shared_ground_truth_convergence_seeds_partd_' + ('' if kind == 'fmpe' else 'cfmpe_')
                        + f'{task}.json')
    cfg0 = json.loads((RUNS / ref / 'config.json').read_text(encoding='utf-8'))
    assert cfg0['epochs'] == EPOCHS and cfg0['alpha'] == 1.0 and cfg0['param_budget'] == 3_000_000
    pc = json.loads((OUT / f'fr3_shared_ground_truth_convergence_seeds_partc_pair{pair}.json').read_text(encoding='utf-8'))
    data0 = pc['seeds'][0]['data_sha256']
    assert pc['seeds'][0]['run'] == ref

    if not (RUNS / run / 'model.pt').exists() or not (RUNS / run / 'summary.json').exists():
        if not gpu_free():
            raise SystemExit('GPU not free')
        argv = ['--problem', task, '--alpha', 1, '--param-budget', BUDGET, '--epochs', EPOCHS, '--seed', 0,
                '--data-seed', 0, '--device', 'cuda', '--run-name', run]
        given = {'problem', 'alpha', 'param_budget', 'epochs', 'seed', 'data_seed', 'device', 'run_name'}
        dests = (vars(tf.parse_args(['--problem', task])) if kind == 'fmpe'
                 else vars(tc.parse_args(['--problem', task])[1]))
        for k in dests:
            if k not in given and cfg0.get(k) is not None:
                argv += ['--' + k.replace('_', '-'), cfg0[k]]
        sh([PY, '-u', 'experiments/train_fmpe.py' if kind == 'fmpe' else 'experiments/train_conditional_fmpe.py'] + argv)
    cfg = json.loads((RUNS / run / 'config.json').read_text(encoding='utf-8'))
    diff = {k: [cfg0.get(k), cfg.get(k)] for k in sorted(set(cfg0) | set(cfg)) if cfg0.get(k) != cfg.get(k)}
    unexpected = {k: v for k, v in diff.items() if k not in EXPECTED_DIFF | {'data_seed', 'data_sha256'}}
    stats = train_stats(run)
    flags = flags_of(stats, EPOCHS)
    res = {}
    for split, gt in (('val', GT_VAL), ('test', GT_TEST)):
        if load(result_name(task, kind, run, split)) is None:
            evaluate(kind, run, split, 0)
        r = flat(load(result_name(task, kind, run, split)))
        assert r['gt_sha256'] == gt[task], f"unverified ground truth {r['gt_sha256']}"
        res[split] = {'result': result_name(task, kind, run, split), **r}
    state = {'method': kind, 'task': task, 'run': run, 'reference_3m_seed0': ref, 'param_budget': BUDGET, 'epochs': EPOCHS,
             'width': cfg['hidden_resolved'], 'n_params': cfg['n_params'],
             'data_sha256': cfg['data_sha256'], 'data_sha256_3m_seed0': data0,
             'data_identical_to_3m_seed0': cfg['data_sha256'] == data0,
             'config_diff_vs_3m_seed0': diff, 'unexpected_config_diff': unexpected, 'flags': flags, **stats,
             'val': res['val'], 'test': res['test']}
    state_path.write_text(json.dumps(state, indent=2, default=float), encoding='utf-8')
    print(f"[done {task}] {run}: data identical {state['data_identical_to_3m_seed0']}, config diff {diff}, "
          f"unexpected {unexpected}, flags {flags}, val Err_post {res['val']['err_post_mean']:.6f}, "
          f"test Err_post {res['test']['err_post_mean']:.6f}, pos {res['test']['pos_err_mm_median']:.3f} mm, "
          f"train {stats['train_seconds']:.0f} s", time.strftime('%H:%M:%S'), flush=True)


if __name__ == '__main__':
    main()
