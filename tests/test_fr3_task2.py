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


# ---------------------------------------------------------------- Part 3b: fine-tuning on new data

def test_finetune_on_new_data_draws_one_set_per_epoch_and_fills_on_the_own_data():
    model, train, val = tiny_problem()
    own = tiny_problem()[0]
    calls, fill_losses = [], []

    def new_data(e):
        calls.append(e)
        _, data, _ = tiny_problem(seed=10 + e)
        return data

    res = F.finetune(model, train, val, epochs=3, lr=1e-3, weight_decay=1e-5, grad_clip=10.0, batch_size=50,
                     alpha=1.0, train_for_epoch=new_data)
    ref = F.finetune(own, train, val, epochs=3, lr=1e-3, weight_decay=1e-5, grad_clip=10.0, batch_size=50, alpha=1.0)
    assert calls == [0, 1, 2]
    assert res['rows'][1]['train_loss'] == ref['rows'][1]['train_loss']  # the lr-0 fill ran on the own data
    assert res['val_loss_after'] != ref['val_loss_after']                # then the data differed
    assert res['rows'][-1]['lr'] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):  # the cosine schedule is fixed by the own set's size
        F.finetune(tiny_problem()[0], train, val, epochs=1, lr=1e-3, weight_decay=1e-5, grad_clip=10.0,
                   batch_size=50, alpha=1.0, train_for_epoch=lambda e: tuple(t[:100] for t in train))


def test_fresh_data_seeds_are_never_the_runs_own():
    assert F.fresh_data_seeds({'seed': 0, 'data_seed': None}, 20) == list(range(100, 120))
    with pytest.raises(ValueError):
        F.fresh_data_seeds({'seed': 0, 'data_seed': 105}, 20)
    for run in R.ALL:  # and none of the seeds reaches the benchmark's pose seeds
        import json
        cfg = json.loads((ROOT / 'experiments' / 'runs' / run / 'config.json').read_text(encoding='utf-8'))
        assert max(F.fresh_data_seeds(cfg, 20)) + 10_000 < 20_000


@pytest.mark.parametrize('run', ['fr3_6d_fmpe_e300_s0', 'fr3_5d_cfmpe_e300_s0'])
def test_fresh_train_data_is_built_like_the_runs_own_but_new(run):
    import json
    cfg = json.loads((ROOT / 'experiments' / 'runs' / run / 'config.json').read_text(encoding='utf-8'))
    cfg = {**cfg, 'n_train': 64, 'n_val': 8}
    kind = F.kind_of(cfg)
    own = F.rebuild_data(cfg, kind)[0]
    new = F.fresh_train_data(cfg, kind, 100)
    again = F.fresh_train_data(cfg, kind, 100)
    other = F.fresh_train_data(cfg, kind, 101)
    assert len(new) == len(own) == (2 if kind == 'fmpe' else 3)
    assert all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(new, own))
    assert all(np.array_equal(a, b) for a, b in zip(new, again))  # same seed, same set
    assert not np.array_equal(new[0], own[0]) and not np.array_equal(new[0], other[0])
    # the own data seed goes through the same path: fresh_train_data at the run's seed is its training set
    assert all(np.array_equal(a, b) for a, b in zip(F.fresh_train_data(cfg, kind, F.data_seed_of(cfg)), own))


def test_fresh_names():
    assert F.finetune_name('fr3_6d_fmpe_e300_s0', 20, 1e-4, fresh=True) == 'fr3_6d_fmpe_e300_s0_ft20e_lr0.0001_fresh'
    assert A.seed_of('fr3_6d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh') == 2
    assert A.seed_of('fr3_5d_cfmpe_e300_s0_ft20e_lr1e-05_fresh') == 0


def test_part3b_plans(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr('experiments.run_fr3_task2.subprocess.run', lambda *a, **k: pytest.fail('must not run'))
    monkeypatch.setattr(R, 'RES', tmp_path / 'results')
    monkeypatch.setattr(R, 'RUNS', tmp_path / 'runs')
    val = R.main(['part3b-val', '--solver', 'euler:64'])
    assert len(val) == 2 * 2 * 2  # 2 tasks x 2 settings x (fine-tune + validation)
    tuned = [c for c in val if c[2].endswith('finetune_fmpe.py')]
    assert all('--fresh-data' in c and c[c.index('--epochs') + 1] == '20' for c in tuned)
    assert {c[c.index('--lr') + 1] for c in tuned} == {'0.0001', '1e-05'}
    for c in val:
        if not c[2].endswith('finetune_fmpe.py'):
            assert c[3].endswith('_fresh') and c[c.index('--split') + 1] == 'val'
            assert c[c.index('--name') + 1] == c[3] + '_t2'
    sel = tmp_path / 'sel3b.json'
    monkeypatch.setattr(R, 'SELECTION3B', sel)
    sel.write_text(json.dumps({'solver': 'euler:64', 'tasks': {
        'fr3_6d': {'epochs': 20, 'lr': 1e-4, 'passes': True}, 'fr3_5d': {'epochs': 20, 'lr': 1e-5, 'passes': False}}}))
    test = R.main(['part3b-test', '--solver', 'euler:64'])
    assert len(test) == 4 * 2 and all(c[3].startswith('fr3_6d') for c in test)  # fr3_5d stops at validation
    assert all('--fresh-data' in c for c in test if c[2].endswith('finetune_fmpe.py'))
    assert all(c[3].endswith('_fresh') for c in test if not c[2].endswith('finetune_fmpe.py'))
    sel.write_text(json.dumps({'solver': 'euler:64', 'tasks': {
        t: {'epochs': 20, 'lr': 1e-5, 'passes': False} for t in R.TASKS}}))
    assert R.main(['part3b-test', '--solver', 'euler:64']) == []
    with pytest.raises(SystemExit):
        R.main(['part3b-test', '--solver', 'midpoint:32'])


def test_part3b_selection_rule():
    def d(mean, se=1e-4):
        return {'mean': mean, 'se': se, 'counts': abs(mean) > 2 * se}

    def r(err, d_err, d_pos):
        return {'err_post': err, 'd_err_post': d(d_err), 'd_pos': d(d_pos, 1e-3)}
    both = {(20, 1e-4): r(0.0125, -5e-4, 0.0), (20, 1e-5): r(0.0127, -3e-4, 0.0)}
    assert A.select_fresh(both)['lr'] == 1e-4 and A.select_fresh(both)['passes']
    pos_worse = {(20, 1e-4): r(0.0120, -1e-3, +0.01), (20, 1e-5): r(0.0127, -3e-4, +0.001)}
    sel = A.select_fresh(pos_worse)  # the lower Err_post fails on position, so the other one wins
    assert (sel['lr'], sel['passes']) == (1e-5, True)
    none = {(20, 1e-4): r(0.0129, -1e-4, 0.0), (20, 1e-5): r(0.0131, 1e-4, 0.0)}
    sel = A.select_fresh(none)
    assert (sel['lr'], sel['passes']) == (1e-4, False)


def test_part3b_analysis_end_to_end_on_synthetic_results(monkeypatch, tmp_path):
    import csv
    import json
    res, runs = tmp_path / 'results', tmp_path / 'runs'
    for name, value in (('RES', res), ('RUNS', runs), ('OUT', tmp_path / 'analysis'),
                        ('SELECTION3B', tmp_path / 'analysis' / 'sel3b.json')):
        monkeypatch.setattr(A, name, value)
    (tmp_path / 'analysis').mkdir()
    solver = 'euler:64'
    for task in R.TASKS:  # new data at lr 1e-4 helps on fr3_6d only; own data never helps
        run = R.checkpoints('fmpe', task)[0]
        fake_result(res, R.result_stem(run, solver, 'scale1.0', 'val'), 0.0130)
        for epochs, lr in R.FRESH_SETTINGS:
            fake_result(res, R.result_stem(F.finetune_name(run, epochs, lr), solver, 'scale1.0', 'val'), 0.0131)
            good = task == 'fr3_6d' and lr == 1e-4
            ft = F.finetune_name(run, epochs, lr, fresh=True)
            fake_result(res, R.result_stem(ft, solver, 'scale1.0', 'val'), 0.0120 if good else 0.0131)
            (runs / ft).mkdir(parents=True)
            (runs / ft / 'summary.json').write_text(json.dumps({'val_loss_before': 3.2, 'val_loss_after': 3.18,
                                                                'train_seconds': 520.0, 'fresh_data_seconds': 120.0}))
    A.part3b_val(solver)
    sel = json.loads(A.SELECTION3B.read_text(encoding='utf-8'))
    assert sel['tasks']['fr3_6d']['passes'] and sel['tasks']['fr3_6d']['lr'] == 1e-4
    assert not sel['tasks']['fr3_5d']['passes']
    rows = list(csv.DictReader(open(tmp_path / 'analysis' / 'fr3_task2_part3b-val.csv', encoding='utf-8')))
    new = [r for r in rows if r['data'] == 'new']
    assert len(new) == 4 and all(r['vs_own_err_post_mean'] for r in new)
    for run in R.checkpoints('fmpe', 'fr3_6d') + R.checkpoints('cfmpe', 'fr3_6d'):
        fake_result(res, R.result_stem(run, solver, 'scale1.0', 'test'), 0.0130)
        fake_result(res, R.result_stem(F.finetune_name(run, 20, 1e-4, fresh=True), solver, 'scale1.0', 'test'), 0.0125)
    A.part3_test(solver, 'part3b-test')
    md = (tmp_path / 'analysis' / 'fr3_task2_part3b-test.md').read_text(encoding='utf-8')
    assert 'Missing' not in md and 'fr3_5d: no setting passed' in md
    assert md.count('| before |') == md.count('| after |') == 4 + 1


# ---------------------------------------------------------------- Part 3c: refinement of the samples

from robot_ik import kinematics as KIN  # noqa: E402
from robot_ik import refine as REF  # noqa: E402
from robot_ik.metrics import joint_limit_violations, pose_errors  # noqa: E402


def _solutions(task, n=300, seed=0):
    rng = np.random.RandomState(seed)
    lo, hi = KIN.joint_limits()
    q = lo + 0.05 + (hi - lo - 0.1) * rng.rand(n, 7)  # inside the limits, off the boundary
    p, R_ = KIN.fk(torch.as_tensor(q))
    return q, KIN.encode(p, R_, task).numpy(), rng


def test_so3_log_inverts_the_exponential_up_to_pi():
    from scipy.spatial.transform import Rotation
    rng = np.random.RandomState(1)
    axis = rng.randn(400, 3)
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = np.concatenate([np.zeros(5), rng.uniform(0, np.pi, 390), np.full(5, np.pi - 1e-7)])
    w = axis * angle[:, None]
    R_ = torch.as_tensor(Rotation.from_rotvec(w).as_matrix())
    back = Rotation.from_rotvec(REF.so3_log(R_).numpy()).as_matrix()
    assert np.abs(back - R_.numpy()).max() < 1e-6
    assert np.allclose(np.linalg.norm(REF.so3_log(R_).numpy(), axis=1), angle, atol=1e-6)


def test_clamp_puts_every_joint_inside_and_leaves_inside_joints_alone():
    lo, hi = KIN.joint_limits()
    x = np.stack([lo - 0.3, hi + 0.3, (lo + hi) / 2])[None]
    c = REF.clamp(x)
    assert np.allclose(c[0, 0], lo) and np.allclose(c[0, 1], hi) and np.array_equal(c[0, 2], x[0, 2])
    assert torch.allclose(REF.clamp(torch.as_tensor(x)), torch.as_tensor(c))


@pytest.mark.parametrize('task', ['6d', '5d'])
def test_dls_brings_perturbed_solutions_to_the_target(task):
    q, y, rng = _solutions(task)
    noisy = q + 0.02 * rng.randn(*q.shape)
    if task == '5d':
        noisy[:, 6] = q[:, 6]
    out, seconds = REF.dls(task, noisy[:, None], y, [0, 1, 3, 5], 1e-2)
    errors = {k: pose_errors(task, v, y) for k, v in out.items()}
    assert np.median(errors[0][0]) > 5                                   # mm, before
    assert np.median(errors[1][0]) < np.median(errors[0][0]) / 10        # one step already helps a lot
    pos, ang = errors[5]
    assert np.median(pos) < 1e-6 and np.median(ang) < 1e-6                 # mm and degrees, after 5 steps
    assert np.quantile(pos, 0.99) < 0.05 and np.quantile(ang, 0.99) < 0.05
    assert all(not joint_limit_violations(v).any() for v in out.values())
    assert seconds[0] <= seconds[1] <= seconds[3] <= seconds[5]          # cumulative
    if task == '5d':  # joint 7 is the free roll: never moved, only clamped
        assert np.array_equal(out[5][:, 0, 6], REF.clamp(noisy)[:, 6])


@pytest.mark.parametrize('task', ['6d', '5d'])
def test_dls_does_not_move_exact_solutions(task):
    q, y, _ = _solutions(task, n=100)
    out, _ = REF.dls(task, q[:, None], y, [3], 1e-3)
    assert np.abs(out[3][:, 0] - q).max() < 1e-9


def test_dls_respects_the_limits_when_the_target_is_outside_them():
    lo, hi = KIN.joint_limits()
    q, y, _ = _solutions('6d', n=50)
    q[:, 3] = hi[3] + 0.2                             # the solution itself violates joint 4's limit
    p, R_ = KIN.fk(torch.as_tensor(q))
    y = KIN.encode(p, R_, '6d').numpy()
    out, _ = REF.dls('6d', q[:, None], y, [1, 10], 1e-2)
    assert not joint_limit_violations(out[10]).any()


def test_part3c_plans_and_names(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr('experiments.run_fr3_task2.subprocess.run', lambda *a, **k: pytest.fail('must not run'))
    monkeypatch.setattr(R, 'RES', tmp_path / 'results')
    val = R.main(['part3c-val', '--solver', 'euler:64'])
    assert len(val) == 2 and {c[3] for c in val} == {'fr3_6d_fmpe_e300_s0', 'fr3_5d_fmpe_e300_s0'}
    for c in val:
        assert c[2].endswith('refine_fr3_task2.py') and c[c.index('--split') + 1] == 'val'
        assert c[c.index('--reference') + 1] == R.result_stem(c[3], 'euler:64', 'scale1.0', 'val')
        assert c[c.index('--seed') + 1] == '0'
    assert len(R.jobs('part3c-val', 'euler:64')[0][1]) == 2 + 5 * 3  # raw, clamp, 15 DLS settings
    assert R.refine_stem('fr3_5d_cfmpe_e300_s0', 'euler:64', '_dls3_lam0.01', 'val') == \
        'fr3_5d_fr3_5d_cfmpe_e300_s0_t2_width1-1-1-1-1-1-1_eulerx64_dls3_lam0.01_val'
    assert R.refine_stem('fr3_6d_fmpe_e300_s0', 'euler:64', '_raw', 'test') == 'fr3_6d_fr3_6d_fmpe_e300_s0_t2_eulerx64_raw'
    sel3b, sel3c = tmp_path / 'sel3b.json', tmp_path / 'sel3c.json'
    monkeypatch.setattr(R, 'SELECTION3B', sel3b)
    monkeypatch.setattr(R, 'SELECTION3C', sel3c)
    sel3b.write_text(json.dumps({'solver': 'euler:64', 'tasks': {t: {'epochs': 20, 'lr': 1e-4, 'passes': True}
                                                                 for t in R.TASKS}}))
    sel3c.write_text(json.dumps({'solver': 'euler:64', 'tasks': {'fr3_6d': {'steps': 3, 'damping': 0.01},
                                                                 'fr3_5d': {'steps': 2, 'damping': 0.001}}}))
    test = R.main(['part3c-test', '--solver', 'euler:64'])
    assert len(test) == 16 and sum(c[3].endswith('_fresh') for c in test) == 8
    for c in test:
        assert c[c.index('--steps') + 1] == ('3' if c[3].startswith('fr3_6d') else '2')
        assert c[c.index('--reference') + 1] == R.result_stem(c[3], 'euler:64', 'scale1.0', 'test')


def test_part3c_selection_rule():
    rng = np.random.RandomState(0)
    base = rng.uniform(0.1, 0.3, 200)

    def row(shift):
        return {'success': float((base + shift).mean()), 'per_pose': base + shift + 1e-4 * rng.randn(200)}
    rows = {(k, lam): row(0.5 if k >= 3 else 0.2) for k in R.DLS_STEPS for lam in R.DLS_DAMPINGS}
    rows[(10, 0.1)] = row(0.5 + 1e-6)                 # the highest, but within noise of the 3-step settings
    sel = A.select_refinement(rows)
    assert (sel['steps'], sel['damping']) == (3, 1e-3)
    assert (sel['reference']['steps'], sel['reference']['damping']) == (10, 0.1)
    rows[(10, 0.1)] = row(0.6)                        # clearly the highest: nothing ties with it
    sel = A.select_refinement(rows)
    assert (sel['steps'], sel['damping']) == (10, 0.1) and sel['tied'] == [[10, 0.1]]


def fake_refined(folder, stem, success, err_post=0.013, n=20, raw_check=None):
    import json
    fake_result(folder, stem, err_post, n=n)
    with np.load(folder / f'{stem}.npz') as z:
        arrays = {k: z[k] for k in z.files}
    rng = np.random.RandomState(1)
    s1 = np.clip(success + 1e-3 * rng.randn(n), 0, 1)
    np.savez(folder / f'{stem}.npz', **arrays, err_resim=np.full(n, 1e-3), success_1mm_1deg=s1,
             success_10mm_5deg=np.full(n, 0.95), joint_limit_violation=np.full(n, 0.0), coverage=np.full(n, 0.98))
    js = json.loads((folder / f'{stem}.json').read_text(encoding='utf-8'))
    js['success_rate']['1mm_1deg'] = float(s1.mean())
    js.update(refine_seconds=1.0, sampling_seconds=2.0, raw_check=raw_check)
    (folder / f'{stem}.json').write_text(json.dumps(js), encoding='utf-8')


def test_part3c_analysis_end_to_end_on_synthetic_results(monkeypatch, tmp_path):
    import csv
    import json
    res = tmp_path / 'results'
    for name, value in (('RES', res), ('OUT', tmp_path / 'analysis'),
                        ('SELECTION3B', tmp_path / 'analysis' / 'sel3b.json'),
                        ('SELECTION3C', tmp_path / 'analysis' / 'sel3c.json')):
        monkeypatch.setattr(A, name, value)
    (tmp_path / 'analysis').mkdir()
    solver = 'euler:64'
    check = {'found': True, 'reference': 'ref', 'max_abs_diff_err_post_per_pose': 0.0,
             'max_abs_diff_pos_median_per_pose_mm': 0.0, 'diff_success_1mm_1deg': 0.0}
    for task in R.TASKS:
        run = R.checkpoints('fmpe', task)[0]
        fake_refined(res, R.refine_stem(run, solver, '_raw', 'val'), 0.1, raw_check=check)
        fake_refined(res, R.refine_stem(run, solver, '_clamp', 'val'), 0.11)
        for lam in R.DLS_DAMPINGS:
            for k in R.DLS_STEPS:
                fake_refined(res, R.refine_stem(run, solver, R.refine_tag(k, lam), 'val'), 0.9 if k >= 2 else 0.5)
    A.part3c_val(solver)
    sel = json.loads(A.SELECTION3C.read_text(encoding='utf-8'))['tasks']
    assert all((s['steps'], s['damping']) == (2, 1e-3) for s in sel.values())
    md = (tmp_path / 'analysis' / 'fr3_task2_part3c-val.md').read_text(encoding='utf-8')
    assert 'Missing' not in md and 'raw vs ref' in md
    A.SELECTION3B.write_text(json.dumps({'solver': solver, 'tasks': {t: {'epochs': 20, 'lr': 1e-4, 'passes': True}
                                                                    for t in R.TASKS}}))
    for task in R.TASKS:
        for run in [r for f in R.FAMILIES for r in R.checkpoints(f, task)]:
            for r, s in ((run, 0.1), (F.finetune_name(run, 20, 1e-4, fresh=True), 0.12)):
                fake_refined(res, R.refine_stem(r, solver, '_raw', 'test'), s, raw_check=check)
                fake_refined(res, R.refine_stem(r, solver, '_clamp', 'test'), s + 0.01)
                fake_refined(res, R.refine_stem(r, solver, '_dls2_lam0.001', 'test'), 0.9)
    A.part3c_test(solver)
    md = (tmp_path / 'analysis' / 'fr3_task2_part3c-test.md').read_text(encoding='utf-8')
    model_lines = [ln for ln in md.splitlines() if ln.startswith(('| FMPE', '| cFMPE'))]
    assert 'Missing' not in md and sum('| raw |' in ln for ln in model_lines) == 16
    assert sum('| DLS |' in ln for ln in model_lines) == 2 * 16  # metric row and difference row
    summary_lines = [ln for ln in md.splitlines() if ln.startswith(('| Task 1 |', '| Part 3b |'))]
    assert len(summary_lines) == 2 * 2 * 3  # 3-seed FMPE summary: task x checkpoint x variant
    rows = list(csv.DictReader(open(tmp_path / 'analysis' / 'fr3_task2_part3c-test.csv', encoding='utf-8')))
    assert sum(r['variant'] == 'cross' for r in rows) == 8


def test_parallel_err_post_gives_the_same_values_as_metrics_evaluate():
    from concurrent.futures import ProcessPoolExecutor
    from experiments import refine_fr3_task2 as RF
    from metrics.evaluate import err_post
    from metrics.mmd import mmd
    rng = np.random.RandomState(3)
    x = rng.randn(6, 200, 7)
    gt = [rng.randn(150 + i, 7) + 0.1 for i in range(6)]
    for i in range(6):
        assert RF.mmd_both(x[i], gt[i]) == (mmd(x[i], gt[i]), mmd(x[i], gt[i], unbiased=False))
    with ProcessPoolExecutor(2) as pool:
        par = RF.ParallelErrPost(pool)
        for unbiased in (True, False):
            a, b = par(x, gt, unbiased=unbiased), err_post(x, gt, unbiased=unbiased)
            assert np.array_equal(a[0], b[0]) and a[1] == b[1]
        par.reset()
        y = x + 1.0                                   # new samples after a reset: recomputed, not cached
        assert np.array_equal(par(y, gt)[0], err_post(y, gt)[0])


# ---------------------------------------------------------------- Part 3d: beyond the chosen refinement

def _cost(task, x, y):
    n = x.shape[1]
    _, e = REF.weighted_system(task, x.reshape(-1, 7), np.repeat(y, n, axis=0))
    return (e * e).sum(1)


@pytest.mark.parametrize('task', ['6d', '5d'])
def test_shared_system_gives_exactly_the_dls_step(task):
    q, y, rng = _solutions(task, n=200)
    qt = torch.as_tensor(q + 0.05 * rng.randn(*q.shape))
    yt = torch.as_tensor(y)
    t = REF._targets(task, yt)
    Jw, e = REF._system(task, qt, t)
    via_system = REF._apply(task, qt, REF._solve(Jw, e, 0.1))
    if task == '6d':
        direct = REF._step_6d(qt, t['p_t'], t['R_t'], 0.1)
    else:
        direct = REF._step_5d(qt, t['p_t'], t['a_t'], t['u1'], t['u2'], 0.1)
    assert torch.equal(via_system, direct)
    per_sample = REF._apply(task, qt, REF._solve(Jw, e, torch.full((len(qt),), 0.1, dtype=qt.dtype)))
    assert torch.allclose(per_sample, direct, rtol=0, atol=1e-12)


@pytest.mark.parametrize('task', ['6d', '5d'])
def test_lm_brings_perturbed_solutions_to_the_target_and_never_raises_the_error(task):
    q, y, rng = _solutions(task)
    noisy = q + 0.05 * rng.randn(*q.shape)
    if task == '5d':
        noisy[:, 6] = q[:, 6]
    out, seconds, rate = REF.lm(task, noisy[:, None], y, [0, 1, 10, 30], 0.1)
    pos, ang = pose_errors(task, out[30], y)
    assert np.median(pos) < 1e-6 and np.median(ang) < 1e-6
    assert np.quantile(pos, 0.99) < 0.05 and np.quantile(ang, 0.99) < 0.05
    costs = [_cost(task, out[k], y) for k in (0, 1, 10, 30)]
    assert all((b <= a).all() for a, b in zip(costs, costs[1:]))    # accepted steps only
    assert all(not joint_limit_violations(v).any() for v in out.values())
    assert seconds[0] <= seconds[1] <= seconds[10] <= seconds[30] and 0 < rate[30] <= 1
    if task == '5d':
        assert np.array_equal(out[30][:, 0, 6], REF.clamp(noisy)[:, 6])
    dls_out, _ = REF.dls(task, noisy[:, None], y, [10], 0.1)        # LM 10 is at least as close as DLS 10 here
    assert np.median(pose_errors(task, out[10], y)[0]) <= np.median(pose_errors(task, dls_out[10], y)[0]) + 1e-9


@pytest.mark.parametrize('task', ['6d', '5d'])
def test_lm_does_not_move_exact_solutions(task):
    q, y, _ = _solutions(task, n=100)
    out, _, _ = REF.lm(task, q[:, None], y, [5], 0.1)
    assert np.abs(out[5][:, 0] - q).max() < 1e-9


def test_lm_keeps_the_limits_and_freezes_a_joint_pushed_out_of_them():
    lo, hi = KIN.joint_limits()
    q, _, rng = _solutions('6d', n=60)
    q[:, 3] = hi[3] + 0.2                             # the target's only nearby solution is beyond joint 4's limit
    p, R_ = KIN.fk(torch.as_tensor(q))
    y = KIN.encode(p, R_, '6d').numpy()
    start = q + 0.01 * rng.randn(*q.shape)
    out, _, _ = REF.lm('6d', start[:, None], y, [0, 30], 0.1)
    assert not joint_limit_violations(out[30]).any()
    assert (_cost('6d', out[30], y) <= _cost('6d', out[0], y)).all()
    assert np.mean(out[30][:, 0, 3] == hi[3]) > 0.9      # joint 4 stays at its limit
    assert REF.at_limit('6d', out[30][:, 0]).mean() > 0.9
    free, _ = REF.dls('6d', q[:, None], y, [5], 0.1, clamped=False)   # unclamped: stays at the outside solution
    assert np.abs(free[5][:, 0] - q).max() < 1e-9 and joint_limit_violations(free[5]).all()


def test_at_limit_looks_only_at_the_refined_joints():
    lo, hi = KIN.joint_limits()
    mid = (lo + hi) / 2
    q = np.stack([mid, mid, mid])
    q[1, 6] = hi[6]                                    # joint 7: refined on 6d only
    q[2, 0] = lo[0]
    assert REF.at_limit('6d', q).tolist() == [False, True, True]
    assert REF.at_limit('5d', q).tolist() == [False, False, True]


def test_diagnosis_classes_take_the_first_that_applies():
    from experiments.diagnose_refine_fr3_task2 import CLASSES, classify
    miss = np.array([True, True, True, True, True, False])
    more = np.array([True, False, False, False, True, True])
    free = np.array([True, True, False, False, False, False])
    lim = np.array([True, True, True, False, False, True])
    assert classify(miss, more, free, lim).tolist() == [0, 1, 2, 3, 0, -1] and len(CLASSES) == 4


def test_part3d_plans_and_names(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr('experiments.run_fr3_task2.subprocess.run', lambda *a, **k: pytest.fail('must not run'))
    monkeypatch.setattr(R, 'RES', tmp_path / 'results')
    monkeypatch.setattr(R, 'OUT', tmp_path / 'analysis')       # the diagnosis files go there
    sel3c = tmp_path / 'sel3c.json'
    monkeypatch.setattr(R, 'SELECTION3C', sel3c)
    sel3c.write_text(json.dumps({'solver': 'euler:64', 'tasks': {t: {'steps': 10, 'damping': 0.1} for t in R.TASKS}}))
    val = R.main(['part3d-val', '--solver', 'euler:64'])
    assert len(val) == 6 and {c[3] for c in val} == {'fr3_6d_fmpe_e300_s0', 'fr3_5d_fmpe_e300_s0'}
    mid = [c for c in val if '--solver' in c and c[c.index('--solver') + 1] == 'midpoint:32']
    assert len(mid) == 2
    for c in mid:
        assert c[c.index('--reference') + 1] == R.result_stem(c[3], 'midpoint:32', 'scale1.0', 'val')
        assert '--keep-existing' in c and c[c.index('--steps') + 1] == '10' and '--lm-steps' not in c
    lm = [c for c in val if '--lm-steps' in c and c[2] == 'experiments/refine_fr3_task2.py']
    assert len(lm) == 2
    for c in lm:
        assert c[c.index('--steps') + 1] == '30' and c[c.index('--lm-steps') + 1:c.index('--lm-steps') + 3] == ['10', '30']
        assert c[c.index('--solver') + 1] == 'euler:64' and '--keep-existing' in c
        assert c[c.index('--reference') + 1] == R.result_stem(c[3], 'euler:64', 'scale1.0', 'val')
    diag = [c for c in val if c[2].endswith('diagnose_refine_fr3_task2.py')]
    assert len(diag) == 2 and all(c[c.index('--out') + 1].endswith(f'part3d_diagnosis_{c[3][:6]}.json') for c in diag)
    outs = [p.name for _, o in R.jobs('part3d-val', 'euler:64', json.loads(sel3c.read_text())) for p, _ in o]
    assert 'fr3_6d_fr3_6d_fmpe_e300_s0_t2_midpointx32_dls10_lam0.1_val.json' in outs
    assert 'fr3_5d_fr3_5d_fmpe_e300_s0_t2_eulerx64_lm30_lam0.1_val.json' in outs
    assert 'fr3_6d_fr3_6d_fmpe_e300_s0_t2_eulerx64_dls30_lam0.1_val.json' in outs
    assert not any(n.endswith(('_eulerx64_raw_val.json', '_eulerx64_clamp_val.json', '_eulerx64_dls10_lam0.1_val.json'))
                   for n in outs)                       # Part 3c's own files are not outputs of Part 3d


def test_part3d_rules():
    def d(mean, se=0.01):
        return {'mean': mean, 'se': se, 'counts': abs(mean) > 2 * se}

    def c(succ1, err_post):
        return {'succ1': d(succ1), 'err_post': d(err_post)}
    assert A.midpoint_passes(c(0.0, -0.05)) and not A.midpoint_passes(c(-0.05, -0.05))
    assert not A.midpoint_passes(c(0.0, -0.01))                          # Err_post gain within noise
    assert A.refinement_passes(c(0.05, 0.0)) and not A.refinement_passes(c(0.05, 0.05))
    assert not A.refinement_passes(c(0.01, 0.0))
    assert A.choose_refinement(c(0.05, 0), c(0.08, 0), c(0.03, 0)) == 'LM 30'
    assert A.choose_refinement(c(0.05, 0), c(0.06, 0), c(0.01, 0)) == 'DLS 30'     # LM within noise of DLS 30
    assert A.choose_refinement(c(0.0, 0), c(0.06, 0), c(0.06, 0)) == 'LM 30'
    assert A.choose_refinement(c(0.05, 0), c(0.0, 0), c(-0.05, 0)) == 'DLS 30'
    assert A.choose_refinement(c(0.0, 0), c(0.0, 0), c(0.0, 0)) is None


def test_part3d_analysis_end_to_end_on_synthetic_results(monkeypatch, tmp_path):
    import json
    res, out = tmp_path / 'results', tmp_path / 'analysis'
    out.mkdir()
    for name, value in (('RES', res), ('OUT', out), ('SELECTION3C', out / 'sel3c.json'),
                        ('SELECTION3D', out / 'sel3d.json'),
                        ('diagnosis_path', lambda task: out / f'diag_{task}.json')):
        monkeypatch.setattr(A, name, value)
    solver = 'euler:64'
    A.SELECTION3C.write_text(json.dumps({'solver': solver, 'tasks': {t: {'steps': 10, 'damping': 0.1} for t in R.TASKS}}))
    check = {'found': True, 'reference': 'ref', 'max_abs_diff_err_post_per_pose': 0.0,
             'max_abs_diff_pos_median_per_pose_mm': 0.0, 'diff_success_1mm_1deg': 0.0}
    for task in R.TASKS:
        run = R.checkpoints('fmpe', task)[0]
        fake_refined(res, R.refine_stem(run, solver, '_raw', 'val'), 0.1)
        fake_refined(res, R.refine_stem(run, solver, '_dls10_lam0.1', 'val'), 0.96, err_post=0.0117)
        fake_refined(res, R.refine_stem(run, 'midpoint:32', '_raw', 'val'), 0.05, raw_check=check)
        fake_refined(res, R.refine_stem(run, 'midpoint:32', '_dls10_lam0.1', 'val'), 0.96, err_post=0.0110)
        fake_refined(res, R.refine_stem(run, solver, '_dls30_lam0.1', 'val'), 0.97, err_post=0.0117)
        fake_refined(res, R.refine_stem(run, solver, '_lm10_lam0.1', 'val'), 0.965, err_post=0.0117)
        fake_refined(res, R.refine_stem(run, solver, '_lm30_lam0.1', 'val'), 0.99, err_post=0.0117)
        (out / f'diag_{task}.json').write_text(json.dumps({
            'n_samples': 200000, 'n_miss': 6000, 'miss_fraction': 0.03, 'reference': {'steps': 10},
            'lm_iterations': 30, 'lm_fixes': 3000, 'lm_breaks': 10,
            'classes': [{'class': n, 'n': 1500, 'frac_of_misses': 0.25, 'frac_of_samples': 0.0075, 'fixed_by_lm': 700,
                         **({'n_ending_outside_the_limits': 1400} if i == 1 else {})}
                        for i, n in enumerate(('needs more steps', 'solution beyond a limit', 'stuck at a limit',
                                               'stuck elsewhere'))],
            'smallest_singular_value': {'misses': {'median': 0.05, 'frac_below_0.01': 0.1},
                                        'successes': {'median': 0.3, 'frac_below_0.01': 0.01}},
            'raw_start': {'misses': {'within_10mm_5deg': 0.5, 'inside_limits': 0.6},
                          'successes': {'within_10mm_5deg': 0.97, 'inside_limits': 0.96}},
            'misses_at_limit_per_joint': {'joint 4': {'lower': 0, 'upper': 900}, 'joint 1': {'lower': 0, 'upper': 0}},
            'misses_per_pose': {'poses_with_any': 150, 'n_poses': 200, 'max': 0.4}}))
    A.part3d_val(solver)
    sel = json.loads(A.SELECTION3D.read_text(encoding='utf-8'))['tasks']
    for s in sel.values():
        assert s['midpoint_dls']['passes'] and s['lm30']['passes'] and s['dls30']['passes']
        assert s['refinement_choice'] == 'LM 30'
    md = (out / 'fr3_task2_part3d-val.md').read_text(encoding='utf-8')
    assert 'Missing' not in md and 'raw vs ref' in md and 'joint 4 0 lower / 900 upper' in md and 'joint 1' not in md


def test_part3d_test_plan(monkeypatch, tmp_path):
    import json
    monkeypatch.setattr('experiments.run_fr3_task2.subprocess.run', lambda *a, **k: pytest.fail('must not run'))
    monkeypatch.setattr(R, 'RES', tmp_path / 'results')
    for name, sel in (('SELECTION3B', {'solver': 'euler:64', 'tasks': {t: {'epochs': 20, 'lr': 1e-4, 'passes': True}
                                                                       for t in R.TASKS}}),
                      ('SELECTION3D', {'solver': 'euler:64', 'tasks': {
                          'fr3_6d': {'refinement_choice': 'LM 30', 'reference': {'steps': 10, 'damping': 0.1}},
                          'fr3_5d': {'refinement_choice': None, 'reference': {'steps': 10, 'damping': 0.1}}}})):
        (tmp_path / f'{name}.json').write_text(json.dumps(sel))
        monkeypatch.setattr(R, name, tmp_path / f'{name}.json')
    test = R.main(['part3d-test', '--solver', 'euler:64'])
    assert len(test) == 8 and all(c[3].startswith('fr3_6d') for c in test)   # 5d: nothing passed
    assert sum(c[3].endswith('_fresh') for c in test) == 4
    for c in test:
        assert c[c.index('--lm-steps') + 1] == '30' and '--steps' not in c and '--keep-existing' in c
        assert c[c.index('--reference') + 1] == R.result_stem(c[3], 'euler:64', 'scale1.0', 'test')
    assert R.choice_variant('DLS 30', 0.1) == (['--steps', 30, '--damping', '0.1'], '_dls30_lam0.1')
    assert R.choice_variant('LM 30', 0.1)[1] == '_lm30_lam0.1'


def test_quick_raw_check_matches_the_scored_samples(tmp_path):
    import json
    from experiments import refine_fr3_task2 as RF
    q, y, rng = _solutions('6d', n=20)
    x = q[:, None] + 0.01 * rng.randn(20, 30, 7)
    pos, _ = pose_errors('6d', x, y)
    s1 = RF.success_per_pose('6d', x, y)['success_1mm_1deg'].mean()
    np.savez(tmp_path / 'ref.npz', pos_err_mm_median=np.median(pos, axis=1))
    (tmp_path / 'ref.json').write_text(json.dumps({'success_rate': {'1mm_1deg': float(s1)}}))
    c = RF.quick_raw_check('6d', x, y, 'ref', tmp_path)
    assert c['found'] and c['max_abs_diff_pos_median_per_pose_mm'] == 0 and c['diff_success_1mm_1deg'] == 0
    c = RF.quick_raw_check('6d', x + 1e-3, y, 'ref', tmp_path)
    assert c['max_abs_diff_pos_median_per_pose_mm'] > 0
    assert RF.quick_raw_check('6d', x, y, 'nope', tmp_path) == {'reference': 'nope', 'found': False}


def test_part3d_test_analysis_end_to_end_on_synthetic_results(monkeypatch, tmp_path):
    import csv
    import json
    res, out = tmp_path / 'results', tmp_path / 'analysis'
    out.mkdir()
    for name, value in (('RES', res), ('OUT', out), ('SELECTION3B', out / 'sel3b.json'),
                        ('SELECTION3C', out / 'sel3c.json'), ('SELECTION3D', out / 'sel3d.json')):
        monkeypatch.setattr(A, name, value)
    solver = 'euler:64'
    A.SELECTION3B.write_text(json.dumps({'solver': solver, 'tasks': {t: {'epochs': 20, 'lr': 1e-4, 'passes': True}
                                                                    for t in R.TASKS}}))
    A.SELECTION3C.write_text(json.dumps({'solver': solver, 'tasks': {t: {'steps': 10, 'damping': 0.1} for t in R.TASKS}}))
    A.SELECTION3D.write_text(json.dumps({'solver': solver, 'tasks': {
        t: {'refinement_choice': 'LM 30', 'reference': {'steps': 10, 'damping': 0.1}} for t in R.TASKS}}))
    check = {'found': True, 'reference': 'ref', 'kind': 'quick', 'max_abs_diff_pos_median_per_pose_mm': 0.0,
             'diff_success_1mm_1deg': 0.0}
    for task in R.TASKS:
        for run in [r for f in R.FAMILIES for r in R.checkpoints(f, task)]:
            for r in (run, F.finetune_name(run, 20, 1e-4, fresh=True)):
                fake_refined(res, R.refine_stem(r, solver, '_raw', 'test'), 0.1)
                fake_refined(res, R.refine_stem(r, solver, '_dls10_lam0.1', 'test'), 0.96)
                fake_refined(res, R.refine_stem(r, solver, '_lm30_lam0.1', 'test'), 0.99, raw_check=check)
    A.part3d_test(solver)
    md = (out / 'fr3_task2_part3d-test.md').read_text(encoding='utf-8')
    assert 'Missing' not in md and 'quick check, Err_post not rescored' in md
    rows = list(csv.DictReader(open(out / 'fr3_task2_part3d-test.csv', encoding='utf-8')))
    assert sum(r['variant'] == 'LM 30' for r in rows) == 16 and sum(r['variant'] == 'cross' for r in rows) == 8
    lm = [r for r in rows if r['variant'] == 'LM 30']
    assert all(float(r['dref_succ1_mean']) > 0.02 for r in lm)
