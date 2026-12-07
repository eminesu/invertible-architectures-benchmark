"""FR3 Task 2 driver and analysis: plans, names and decision rules on synthetic numbers; never runs a model."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments import analyze_fr3_task2 as A
from experiments import run_fr3_task2 as R
from experiments.evaluate_fmpe import count_abs_gt, latent_kwargs, latent_tag

ROOT = Path(__file__).resolve().parents[1]


def test_plan_never_executes_by_default(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('a default plan must not launch an evaluation')

    monkeypatch.setattr('experiments.run_fr3_task2.subprocess.run', forbidden)
    monkeypatch.setattr(R, 'RES', Path('nonexistent-results-folder'))  # nothing counts as finished
    val = R.main(['part1-val'])
    assert len(val) == 8                      # 4 seed-0 checkpoints x 2 solvers
    assert len(R.main(['part1-test'])) == 16  # 8 checkpoints x 2 solvers
    assert len(R.main(['part2-val', '--solver', 'euler:64'])) == 4 * 4 + 4 * 5  # 4 new settings + 5 calibrations
    assert len(R.main(['part2-tail', '--solver', 'midpoint:32'])) == 2
    assert 'Plan only' in capsys.readouterr().out
    calibrations = [c for c in R.main(['part2-val', '--solver', 'euler:64']) if 'calibration' in c[2]]
    assert len(calibrations) == 20
    for cmd in calibrations:  # cFMPE through the FR3 adapter (its prior), FMPE through the shared script
        script = 'evaluate_fr3_fif_cfmpe_calibration.py' if '_cfmpe_' in cmd[4] else 'evaluate_calibration.py'
        assert cmd[2].endswith(script) and cmd[cmd.index('--split') + 1] == 'val'
    for cmd in val:
        assert cmd[cmd.index('--seed') + 1] == '0' and '--redraw-nonfinite' in cmd and '--execute' not in cmd
        if 'evaluate_conditional_fmpe.py' in cmd[2]:
            assert cmd[cmd.index('--chunk') + 1] == '8192'  # as in Task 1


def test_checkpoints_are_the_eight_task1_runs():
    assert len(R.ALL) == 8 and len(R.SEED0) == 4
    assert all((ROOT / 'experiments' / 'runs' / run / 'model.pt').exists() for run in R.ALL)
    assert not any('_a0_' in r or '_p1000000_' in r or '_p10000000_' in r for r in R.ALL)


def test_task2_names_never_collide_with_task1_results():
    for run in R.ALL:
        for split in ('val', 'test'):
            for solver in R.SOLVERS:
                for setting in R.LATENTS:
                    stem = R.result_stem(run, solver, setting, split)
                    assert '_t2' in stem and stem != A.task1_stem(run, split)
    assert R.result_stem('fr3_6d_fmpe_e300_s1_d0', 'midpoint:32', 'scale0.5', 'val') == \
        'fr3_6d_fr3_6d_fmpe_e300_s1_d0_t2_midpointx32_ls0.5_val'
    assert R.result_stem('fr3_5d_cfmpe_e300_s0', 'euler:64', 'trunc4.5', 'test') == \
        'fr3_5d_fr3_5d_cfmpe_e300_s0_t2_width1-1-1-1-1-1-1_eulerx64_tr4.5'
    assert A.task1_stem('fr3_5d_cfmpe_e300_s0', 'val') == 'fr3_5d_fr3_5d_cfmpe_e300_s0_width1-1-1-1-1-1-1_eulerx64_val'


def test_ground_truth_hashes_are_the_installed_ones():
    script = (ROOT / 'scripts' / 'install_fr3_ground_truth.sh').read_text(encoding='utf-8')
    assert set(R.GT_VAL.values()) | set(R.GT_TEST.values()) == set(re.findall(r'\b[0-9a-f]{64}\b', script))


def test_latent_names_and_kwargs():
    assert latent_tag() == '' and latent_kwargs() == {}
    assert latent_tag(0.5) == '_ls0.5' and latent_kwargs(0.5) == {'latent_scale': 0.5}
    assert latent_tag(1.0, 4.5) == '_tr4.5' and latent_kwargs(1.0, 4.5) == {'truncate_radius': 4.5}


def test_count_abs_gt_counts_only_finite_large_samples():
    counter = {}
    x = torch.tensor([[[0.0, 1.0], [11.0, 0.0], [float('nan'), 20.0], [-10.5, 30.0]]])
    out = count_abs_gt(lambda y, n: x, counter)(None, 4)
    assert out is x and counter['big'] == 2


def test_paired_difference():
    rng = np.random.RandomState(0)
    a = rng.rand(1000)
    d = A.paired(a, a - 0.01 + 1e-4 * rng.randn(1000))
    assert d['counts'] and abs(d['mean'] + 0.01) < 1e-4 and d['se'] < 1e-5
    assert not A.paired(a, a + 1e-3 * rng.randn(1000))['counts']
    assert A.criterion_verdict(-4e-4) == 'tie' and A.criterion_verdict(-6e-4) == 'better'


def comparison(d_post, d_pos, se=1e-4):
    return {'err_post': {'mean': d_post, 'se': se, 'counts': abs(d_post) > 2 * se},
            'pos': {'mean': d_pos, 'se': se, 'counts': abs(d_pos) > 2 * se}}


def test_solver_rule_needs_every_fmpe_checkpoint():
    six_better = [comparison(-1e-3, 0.0)] * 6
    assert A.decide_solver(six_better)[0] == 'midpoint:32'
    assert A.decide_solver(six_better[:5] + [comparison(-1e-5, 0.0)])[0] == 'euler:64'   # within noise
    assert A.decide_solver(six_better[:5] + [comparison(-1e-3, 1e-3)])[0] == 'euler:64'  # position worse
    assert A.decide_solver([])[0] == 'euler:64'


def row(err_post, success, d_mean=None, se=1e-4):
    d = None if d_mean is None else {'mean': d_mean, 'se': se, 'counts': abs(d_mean) > 2 * se}
    return {'err_post': err_post, 'success_1mm_1deg': success, 'd_err_post': d}


def test_latent_selection_rule():
    rows = {'scale1.0': row(0.0130, 0.10), 'scale0.75': row(0.0125, 0.12, -5e-4),
            'scale0.5': row(0.0150, 0.20, 2e-3), 'scale0.25': row(0.0300, 0.30, 1.7e-2),
            'trunc4.5': row(0.01299, 0.10, -1e-5)}
    sel = A.select_setting(rows)
    assert sel == {'chosen': 'scale0.75', 'success_best': 'scale0.25', 'test_settings': ['scale0.75', 'scale0.25']}
    no_gain = {k: v for k, v in rows.items() if k in ('scale1.0', 'trunc4.5')}
    assert A.select_setting(no_gain) == {'chosen': 'scale1.0', 'success_best': 'scale1.0', 'test_settings': []}


def test_tail_probability():
    assert A.tail_probability('trunc4.5') == 0.0
    assert 0.003 < A.tail_probability('scale1.0') < 0.007   # Task 1 measured 0.005 at radius 4.5
    assert A.tail_probability('scale0.5') < 1e-12


# ---------------------------------------------------------------- Part 3: fine-tuning

from experiments import finetune_fmpe as F  # noqa: E402
from models.fmpe import FMPE  # noqa: E402


def tiny_problem(seed=0, n_train=200, n_val=50):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_train + n_val, 3, generator=g)
    y = torch.cat([x[:, :2] + 0.1 * torch.randn(len(x), 2, generator=g), x[:, 2:].sin()], 1)
    torch.manual_seed(seed)  # the same initial weights for the same seed
    model = FMPE(3, 3, 16, n_blocks=1, alpha=1.0)
    model.set_normalization(x[:n_train], y[:n_train])
    return model, (x[:n_train], y[:n_train]), (x[n_train:], y[n_train:])


def test_finetune_fill_keeps_the_weights_then_moves_them_and_ends_at_lr_0():
    model, train, val = tiny_problem()
    start = {k: v.clone() for k, v in model.state_dict().items()}
    res = F.finetune(model, train, val, epochs=2, lr=1e-3, weight_decay=1e-5, grad_clip=10.0, batch_size=50,
                     alpha=1.0, fill_epochs=1)
    phases = [r['phase'] for r in res['rows']]
    assert phases == ['before', 'fill (lr 0)', 'fine-tune', 'fine-tune']
    assert res['rows'][1]['val_loss'] == res['rows'][0]['val_loss'] == res['val_loss_before']  # fill moved nothing
    assert res['rows'][-1]['lr'] == pytest.approx(0.0, abs=1e-12)
    moved = [k for k, v in model.state_dict().items() if not torch.equal(v, start[k])]
    assert moved and not any(k.endswith(('_mean', '_std')) for k in moved)  # weights only, never the normalisation


def test_finetune_without_fill_and_its_validation_noise_is_fixed():
    a, train, val = tiny_problem()
    b = tiny_problem()[0]
    ra = F.finetune(a, train, val, epochs=1, lr=1e-3, weight_decay=1e-5, grad_clip=10.0, batch_size=50,
                    alpha=1.0, fill_epochs=0, seed=3)
    rb = F.finetune(b, train, val, epochs=1, lr=1e-3, weight_decay=1e-5, grad_clip=10.0, batch_size=50,
                    alpha=1.0, fill_epochs=0, seed=3)
    assert [r['phase'] for r in ra['rows']] == ['before', 'fine-tune']
    assert ra['val_loss_after'] == rb['val_loss_after']  # same seed, same result


def test_finetune_name_round_trips_through_the_command_line():
    assert F.finetune_name('fr3_6d_fmpe_e300_s0', 5, 1e-5) == 'fr3_6d_fmpe_e300_s0_ft5e_lr1e-05'
    assert F.finetune_name('fr3_5d_cfmpe_e300_s0', 20, 1e-4) == 'fr3_5d_cfmpe_e300_s0_ft20e_lr0.0001'
    for lr in R.FT_LRS:  # the driver passes f'{lr:g}'; finetune_fmpe.py parses it back to a float
        assert F.finetune_name('r', 1, float(f'{lr:g}')) == F.finetune_name('r', 1, lr)
    assert A.seed_of('fr3_6d_fmpe_e300_s2_d0_ft5e_lr1e-05') == 2 and A.seed_of('fr3_5d_cfmpe_e300_s0_ft1e_lr0.0001') == 0


def test_data_seed_and_recorded_data_hash(tmp_path):
    assert F.data_seed_of({'seed': 0, 'data_seed': None}) == 0 and F.data_seed_of({'seed': 1}) == 1
    assert F.data_seed_of({'seed': 2, 'data_seed': 0}) == 0
    cfg = {'data_sha256': {'train': 'a', 'val': 'b'}}
    assert F.expected_data_sha256('x', cfg, tmp_path / 'none.csv') == {'train': 'a', 'val': 'b'}
    table = tmp_path / 'partc.csv'
    table.write_text('run,train_sha256,val_sha256\nx,c,d\n', encoding='utf-8')
    assert F.expected_data_sha256('x', {}, table) == {'train': 'c', 'val': 'd'}
    assert F.expected_data_sha256('y', {}, table) is None


def test_every_checkpoint_has_a_recorded_data_hash():
    import json
    for run in R.ALL:
        cfg = json.loads((ROOT / 'experiments' / 'runs' / run / 'config.json').read_text(encoding='utf-8'))
        assert F.kind_of(cfg) == R.family_of(run)
        sha = F.expected_data_sha256(run, cfg)
        assert sha and len(sha['train']) == len(sha['val']) == 64
        assert F.data_seed_of(cfg) == 0  # all eight were trained on the seed-0 data


def test_same_normalization():
    model, train, _ = tiny_problem()
    ref = tiny_problem()[0]
    assert F.same_normalization(model, ref)
    ref.set_normalization(train[0] * 2, train[1])
    assert not F.same_normalization(model, ref)


def test_part3_plans(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr('experiments.run_fr3_task2.subprocess.run', lambda *a, **k: pytest.fail('must not run'))
    monkeypatch.setattr(R, 'RES', tmp_path / 'results')
    monkeypatch.setattr(R, 'RUNS', tmp_path / 'runs')
    grid = R.main(['part3-grid', '--solver', 'euler:64'])
    assert len(grid) == 2 * 6 * 2  # 2 tasks x 6 settings x (fine-tune + validation)
    tuned = [c for c in grid if c[2].endswith('finetune_fmpe.py')]
    assert {c[3] for c in tuned} == {'fr3_6d_fmpe_e300_s0', 'fr3_5d_fmpe_e300_s0'}
    for c in grid:
        if not c[2].endswith('finetune_fmpe.py'):
            assert c[c.index('--split') + 1] == 'val' and c[c.index('--solver') + 1] == 'euler:64'
            assert '_ft' in c[3] and c[c.index('--name') + 1] == c[3] + '_t2'
    sel = tmp_path / 'sel.json'
    sel.write_text(json.dumps({'solver': 'euler:64', 'tasks': {'fr3_6d': {'epochs': 5, 'lr': 1e-5},
                                                                'fr3_5d': {'epochs': 1, 'lr': 1e-4}}}))
    monkeypatch.setattr(R, 'SELECTION3', sel)
    test = R.main(['part3-test', '--solver', 'euler:64'])
    assert len(test) == 8 * 2  # 8 checkpoints x (fine-tune + test)
    for c in test:
        if c[2].endswith('finetune_fmpe.py'):
            want = ('5', '1e-05') if c[3].startswith('fr3_6d') else ('1', '0.0001')
            assert (c[c.index('--epochs') + 1], c[c.index('--lr') + 1]) == want
        else:
            assert c[c.index('--split') + 1] == 'test'
    with pytest.raises(SystemExit):
        R.main(['part3-test', '--solver', 'midpoint:32'])  # the selection was made at Euler


def test_part3_selection_rule():
    def r(err, d_mean, se=1e-4):
        return {'err_post': err, 'd_err_post': {'mean': d_mean, 'se': se, 'counts': abs(d_mean) > 2 * se}}
    rows = {(1, 1e-5): r(0.0130, -1e-5), (5, 1e-5): r(0.0125, -5e-4), (20, 1e-4): r(0.0127, -3e-4)}
    assert A.select_finetune(rows) == {'epochs': 5, 'lr': 1e-5, 'beats_checkpoint': True,
                                       'd_err_post_mean': -5e-4, 'd_err_post_se': 1e-4}
    worse = {(1, 1e-5): r(0.0131, 1e-5), (5, 1e-4): r(0.0131, 1e-5), (20, 1e-4): r(0.0140, 1e-3)}
    sel = A.select_finetune(worse)  # still chosen for test, but flagged
    assert (sel['epochs'], sel['lr'], sel['beats_checkpoint']) == (1, 1e-5, False)


def fake_result(folder, stem, err_post, n=20, seed=0):
    """A metrics/results pair (json + npz) with the fields the analysis reads; the same poses for every stem."""
    import json
    rng = np.random.RandomState(seed)
    per_pose = err_post + 1e-4 * rng.randn(n)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f'{stem}.npz', err_post=per_pose, pos_err_mm_median=np.full(n, 1.5),
             rot_err_deg_median=np.full(n, 0.5), y_star=np.arange(n * 3.0).reshape(n, 3))
    (folder / f'{stem}.json').write_text(json.dumps({
        'err_post': {'mean': float(per_pose.mean())}, 'err_resim': {'mean': 0.01},
        'pos_err_mm': {'median': 1.5, 'p95': 9.0}, 'rot_err_deg': {'median': 0.5, 'p95': 3.0},
        'success_rate': {'1mm_1deg': 0.1, '10mm_5deg': 0.9}, 'joint_limit_violation_fraction': 0.01,
        'coverage': {'mean': 0.95}, 'inference_seconds': 2.0, 'n_conditions': n, 'n_samples': 1000,
        'gt_sha256': 'x'}), encoding='utf-8')


def test_part3_analysis_end_to_end_on_synthetic_results(monkeypatch, tmp_path):
    import json
    res, runs = tmp_path / 'results', tmp_path / 'runs'
    for name, value in (('RES', res), ('RUNS', runs), ('OUT', tmp_path / 'analysis'),
                        ('SELECTION3', tmp_path / 'analysis' / 'sel3.json')):
        monkeypatch.setattr(A, name, value)
    (tmp_path / 'analysis').mkdir()
    solver = 'euler:64'
    for task in R.TASKS:  # checkpoint 0.0130; the 5-epoch, lr 1e-5 run is clearly better, the others not
        run = R.checkpoints('fmpe', task)[0]
        fake_result(res, R.result_stem(run, solver, 'scale1.0', 'val'), 0.0130)
        for e in R.FT_EPOCHS:
            for lr in R.FT_LRS:
                ft = F.finetune_name(run, e, lr)
                fake_result(res, R.result_stem(ft, solver, 'scale1.0', 'val'), 0.0120 if (e, lr) == (5, 1e-5) else 0.0131)
                (runs / ft).mkdir(parents=True)
                (runs / ft / 'summary.json').write_text(json.dumps({'val_loss_before': 3.2, 'val_loss_after': 3.19,
                                                                    'train_seconds': 150.0}), encoding='utf-8')
    A.part3_grid(solver)
    sel = json.loads(A.SELECTION3.read_text(encoding='utf-8'))
    assert sel['solver'] == solver
    for task in R.TASKS:
        assert (sel['tasks'][task]['epochs'], sel['tasks'][task]['lr'], sel['tasks'][task]['beats_checkpoint']) == (5, 1e-5, True)
    for task in R.TASKS:  # test: before = Part 1 result, after = fine-tuned result
        for run in R.checkpoints('fmpe', task) + R.checkpoints('cfmpe', task):
            fake_result(res, R.result_stem(run, solver, 'scale1.0', 'test'), 0.0130)
            fake_result(res, R.result_stem(F.finetune_name(run, 5, 1e-5), solver, 'scale1.0', 'test'), 0.0125)
    A.part3_test(solver)
    md = (tmp_path / 'analysis' / 'fr3_task2_part3-test.md').read_text(encoding='utf-8')
    # 8 checkpoint rows per state, plus one row per state in each task's FMPE seed summary
    assert 'Missing' not in md and md.count('| before |') == md.count('| after |') == 8 + 2
    rows = list(__import__('csv').DictReader(open(tmp_path / 'analysis' / 'fr3_task2_part3-test.csv', encoding='utf-8')))
    assert len(rows) == 16 and all(float(r['d_err_post_mean']) < 0 for r in rows if r['state'] == 'after')
    with pytest.raises(SystemExit):
        A.part3_test('midpoint:32')
