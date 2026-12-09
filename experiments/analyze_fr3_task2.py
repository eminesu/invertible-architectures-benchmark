"""Tables and decisions of FR3 Task 2 (experiments/run_fr3_task2.py; rules in
docs/reports/2026-12-06_fr3-task2-sampling.md, fixed before any run).

    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part1-val
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part1-test    # writes the solver decision
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part2-val     # writes the latent selection
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part2-test
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3-grid    # writes the fine-tuning selection
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3-test
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3b-val    # writes the Part 3b selection
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3b-test
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3c-val    # writes the Part 3c selection
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3c-test
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3d-val    # writes the Part 3d selection
    .venv/Scripts/python.exe experiments/analyze_fr3_task2.py part3d-test

Every comparison is paired: both results score the same poses from the same x(0) draws (evaluation seed
0), and the per-pose differences give a mean and its standard error. A difference counts when it is more
than 2 standard errors from zero. The criterion's rule (|difference of the mean Err_post| < 5e-4 is a tie)
is reported next to it. Writes metrics/analysis/fr3_task2_<stage>.{csv,md} and prints the markdown.
Reads only; never runs a model.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.finetune_fmpe import finetune_name
from experiments.run_fr3_task2 import (ALL, CFMPE_TAG, DECISION, DLS_DAMPINGS, DLS_MORE, DLS_STEPS, FAMILIES,
                                       FRESH_SETTINGS, FT_EPOCHS, FT_LRS, LATENTS, LM_DAMPING, LM_STEPS, MIDPOINT, OUT,
                                       RES, RUNS, SEED0, SELECTION, SELECTION3, SELECTION3B, SELECTION3C, SELECTION3D,
                                       SOLVERS, TAIL_RADIUS, TASKS, calibration_stem, checkpoints, diagnosis_path,
                                       family_of, fresh_runs, lm_tag, refine_stem, refine_tag, result_stem, tail_stem,
                                       task_of)

CRITERION_TIE = 5e-4  # the criterion's oracle noise on Err_post
Z = 2.0               # standard errors for a paired difference to count
X_DIMS = 7            # FR3 joints: the base Gaussian's dimension
LABEL = {'fmpe': 'FMPE α=1 3M', 'cfmpe': 'cFMPE 3M'}


# ---------------------------------------------------------------- loading

def seed_of(run):
    """Training seed of a Task 1 run or of its fine-tuned copy (<run>_ft<E>e_lr<lr>[_fresh])."""
    return int(re.search(r'_s(\d+)(_d\d+)?(_ft\d+e_lr[^_]+(_fresh)?)?$', run).group(1))


def load(stem):
    """(summary, per-pose arrays) of metrics/results/<stem>.{json,npz}, or None if not there."""
    js, npz = RES / f'{stem}.json', RES / f'{stem}.npz'
    if not js.exists():
        return None
    summary = json.loads(js.read_text(encoding='utf-8'))
    arrays = {}
    if npz.exists():
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
    return summary, arrays


def load_json(stem):
    p = RES / f'{stem}.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def task1_stem(run, split):
    """Eminesu's Euler x 64 result of the same checkpoint (Task 1), for the reproduction check."""
    width = f'_{CFMPE_TAG}' if family_of(run) == 'cfmpe' else ''
    return f'{task_of(run)}_{run}{width}_eulerx64' + ('_val' if split == 'val' else '')


def flat(summary):
    ang = 'rot_err_deg' if 'rot_err_deg' in summary else 'axis_err_deg'
    n = summary['n_conditions'] * summary['n_samples']
    return {
        'err_post': summary['err_post']['mean'], 'err_resim': summary['err_resim']['mean'],
        'pos_median_mm': summary['pos_err_mm']['median'], 'pos_p95_mm': summary['pos_err_mm']['p95'],
        'ang_median_deg': summary[ang]['median'], 'ang_p95_deg': summary[ang]['p95'],
        'success_1mm_1deg': summary['success_rate']['1mm_1deg'],
        'success_10mm_5deg': summary['success_rate']['10mm_5deg'],
        'joint_limit_violation': summary['joint_limit_violation_fraction'],
        'coverage_mean': summary['coverage']['mean'],
        'seconds_per_1e6': summary['inference_seconds'] / n * 1e6,
        'n_redrawn_nonfinite': summary.get('n_redrawn_nonfinite'),
        'n_abs_gt_10rad': summary.get('n_abs_gt_10rad'),
        'gt_sha256': summary.get('gt_sha256'),
    }


def per_pose(arrays):
    ang = 'rot_err_deg_median' if 'rot_err_deg_median' in arrays else 'axis_err_deg_median'
    return {'err_post': arrays['err_post'], 'pos': arrays['pos_err_mm_median'], 'ang': arrays[ang],
            'y_star': arrays['y_star']}


def calib_fields(rep):
    if rep is None:
        return {}
    out = {'calib_marginal_signed': rep['marginal']['signed_error'], 'calib_marginal': rep['marginal']['verdict'],
           'calib_joint_signed': rep['joint']['signed_error'], 'calib_joint': rep['joint']['verdict']}
    if 'spread_vs_ground_truth' in rep:
        s = rep['spread_vs_ground_truth']
        out.update(spread_ratio=s['median_ratio'], frac_too_narrow=s['frac_too_narrow'])
    return out


# ---------------------------------------------------------------- statistics

def paired(a, b):
    """b - a per pose: mean, standard error and whether it is more than Z standard errors from 0."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float('nan')
    return {'mean': mean, 'se': se, 'counts': bool(abs(mean) > Z * se)}


def compare(base, other):
    """Paired differences other - base on the same poses (asserted)."""
    pb, po = per_pose(base[1]), per_pose(other[1])
    if pb['y_star'].shape != po['y_star'].shape or not np.allclose(pb['y_star'], po['y_star']):
        raise ValueError('the two results do not score the same poses')
    return {k: paired(pb[k], po[k]) for k in ('err_post', 'pos', 'ang')}


def verdict(d, lower_is_better=True):
    if not d['counts']:
        return 'no difference'
    return 'better' if (d['mean'] < 0) == lower_is_better else 'worse'


def criterion_verdict(delta_mean_err_post):
    if abs(delta_mean_err_post) < CRITERION_TIE:
        return 'tie'
    return 'better' if delta_mean_err_post < 0 else 'worse'


def decide_solver(comparisons):
    """Part 1 rule. comparisons: per FMPE test checkpoint, the paired differences midpoint - Euler.
    Midpoint x 32 is chosen only if, on every one, Err_post is lower by more than 2 standard errors and
    the median position error is not higher by more than 2 standard errors; otherwise Euler x 64 stays."""
    ok = [c['err_post']['counts'] and c['err_post']['mean'] < 0
          and not (c['pos']['counts'] and c['pos']['mean'] > 0) for c in comparisons]
    return ('midpoint:32' if comparisons and all(ok) else 'euler:64'), ok


def select_setting(rows):
    """Part 2 rule on one validation checkpoint. rows: {setting: {'err_post', 'success_1mm_1deg',
    'd_err_post' (paired difference to scale1.0; None for scale1.0)}}. A setting is chosen only if its
    Err_post is lower than at scale 1.0 by more than 2 standard errors; the lowest such Err_post wins,
    else scale 1.0 stays. The setting with the highest success at 1 mm / 1 deg is also run on test, as a
    separate row, if it differs."""
    better = [s for s, r in rows.items() if s != 'scale1.0' and r['d_err_post']['counts']
              and r['d_err_post']['mean'] < 0]
    chosen = min(better, key=lambda s: rows[s]['err_post']) if better else 'scale1.0'
    order = [s for s in LATENTS if s in rows]  # ties keep the earlier setting (scale 1.0 first)
    success_best = max(order, key=lambda s: (rows[s]['success_1mm_1deg'], -order.index(s)))
    test_settings = [s for s in dict.fromkeys([chosen, success_best]) if s != 'scale1.0']
    return {'chosen': chosen, 'success_best': success_best, 'test_settings': test_settings}


def tail_probability(setting):
    """P(|x(0)| > TAIL_RADIUS) under the setting: the chance to start where the Task 1 stress test
    found the divergences."""
    from scipy.stats import chi2
    scale, radius = LATENTS[setting]
    if radius is not None and radius <= TAIL_RADIUS:
        return 0.0
    return float(chi2.sf((TAIL_RADIUS / scale) ** 2, X_DIMS))


# ---------------------------------------------------------------- output

def fmt(v, digits=4):
    if v is None:
        return '–'
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return 'yes' if v else 'no'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
        return f'{v:.{digits - 1}e}'
    return f'{v:.{digits}g}'


def pm(d):
    return f"{d['mean']:+.3g} ± {d['se']:.2g}"


def md_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in rows]
    return '\n'.join(lines)


def write(stage, blocks, records):
    OUT.mkdir(parents=True, exist_ok=True)
    md = '\n\n'.join(blocks) + '\n'
    (OUT / f'fr3_task2_{stage}.md').write_text(md, encoding='utf-8')
    if records:
        keys = list(dict.fromkeys(k for r in records for k in r))
        with open(OUT / f'fr3_task2_{stage}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(records)
    enc = sys.stdout.encoding or 'utf-8'  # e.g. cp1254 in a Turkish Windows console: no α, ⁶, −
    print(md.encode(enc, errors='replace').decode(enc))
    print(f'wrote {OUT / f"fr3_task2_{stage}.md"}' + (f' and .csv' if records else ''))


METRIC_HEADERS = ['Err_post', 'Err_resim', 'pos. median (mm)', 'pos. p95 (mm)', 'rot./axis median (°)',
                  'rot./axis p95 (°)', 'success 1 mm/1°', 'success 10 mm/5°', 'joint-limit viol.', 'coverage',
                  's per 10⁶ samples', 'redrawn', 'finite, any joint >10 rad']
METRIC_KEYS = ['err_post', 'err_resim', 'pos_median_mm', 'pos_p95_mm', 'ang_median_deg', 'ang_p95_deg',
               'success_1mm_1deg', 'success_10mm_5deg', 'joint_limit_violation', 'coverage_mean',
               'seconds_per_1e6', 'n_redrawn_nonfinite', 'n_abs_gt_10rad']


# ---------------------------------------------------------------- stages

def part1(split):
    runs = SEED0 if split == 'val' else ALL
    blocks = [f'## Part 1, {split}: Euler × 64 vs midpoint × 32 (both 64 NFE), evaluation seed 0']
    records, metric_rows, diff_rows, repro_rows, fmpe_comparisons, missing = [], [], [], [], [], []
    for run in runs:
        res = {s: load(result_stem(run, s, 'scale1.0', split)) for s in SOLVERS}
        if any(r is None for r in res.values()):
            missing.append(run)
            continue
        for s in SOLVERS:
            m = flat(res[s][0])
            metric_rows.append([LABEL[family_of(run)], task_of(run), seed_of(run), s] + [m[k] for k in METRIC_KEYS])
            records.append({'split': split, 'run': run, 'family': family_of(run), 'task': task_of(run),
                            'seed': seed_of(run), 'solver': s, **m})
        c = compare(res['euler:64'], res['midpoint:32'])
        me, mm = flat(res['euler:64'][0]), flat(res['midpoint:32'][0])
        d_mean = mm['err_post'] - me['err_post']
        diff_rows.append([LABEL[family_of(run)], task_of(run), seed_of(run), d_mean, criterion_verdict(d_mean),
                          pm(c['err_post']), verdict(c['err_post']), pm(c['pos']), verdict(c['pos']),
                          pm(c['ang']), verdict(c['ang']), mm['seconds_per_1e6'] / me['seconds_per_1e6']])
        records.append({'split': split, 'run': run, 'family': family_of(run), 'task': task_of(run),
                        'seed': seed_of(run), 'solver': 'midpoint:32 - euler:64',
                        'd_err_post_mean': d_mean, 'criterion': criterion_verdict(d_mean),
                        'd_err_post_paired': c['err_post']['mean'], 'd_err_post_se': c['err_post']['se'],
                        'd_pos_paired': c['pos']['mean'], 'd_pos_se': c['pos']['se'],
                        'd_ang_paired': c['ang']['mean'], 'd_ang_se': c['ang']['se'],
                        'time_ratio': mm['seconds_per_1e6'] / me['seconds_per_1e6']})
        if family_of(run) == 'fmpe':
            fmpe_comparisons.append(c)
        old = load(task1_stem(run, split))
        if old is not None:
            mo = flat(old[0])
            po, pn = per_pose(old[1]), per_pose(res['euler:64'][1])
            same_poses = po['y_star'].shape == pn['y_star'].shape and np.allclose(po['y_star'], pn['y_star'])
            max_diff = float(np.abs(po['err_post'] - pn['err_post']).max()) if same_poses else None
            repro_rows.append([run, mo['err_post'], me['err_post'], same_poses, max_diff, mo['gt_sha256'] == me['gt_sha256'],
                               mo['seconds_per_1e6'], me['seconds_per_1e6']])
    blocks.append(md_table(['model', 'task', 'seed', 'solver'] + METRIC_HEADERS, metric_rows))
    blocks.append('Midpoint − Euler. Criterion: tie if |Δ mean Err_post| < 5e-4. Paired: per-pose mean ± standard '
                  'error; counts beyond 2 standard errors. Time: midpoint / Euler.')
    blocks.append(md_table(['model', 'task', 'seed', 'Δ mean Err_post', 'criterion', 'Δ Err_post (paired)',
                            'verdict', 'Δ median pos. (mm)', 'verdict', 'Δ median rot./axis (°)', 'verdict',
                            'time ratio'], diff_rows))
    if repro_rows:
        blocks.append('Reproduction: Task 1 Euler × 64 (Eminesu, RTX 3060 Laptop) vs the re-run here.')
        blocks.append(md_table(['checkpoint', 'Err_post Task 1', 'Err_post here', 'same poses',
                                'largest per-pose Δ Err_post', 'same gt_sha256', 's per 10⁶ Task 1',
                                's per 10⁶ here'], repro_rows))
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    if split == 'test' and not missing:
        solver, ok = decide_solver(fmpe_comparisons)
        DECISION.write_text(json.dumps({
            'solver': solver,
            'rule': 'midpoint:32 only if, on all six FMPE test checkpoints, paired Err_post is lower by more than '
                    '2 standard errors and the median position error is not higher by more than 2 standard errors',
            'fmpe_checkpoints_passing': ok}, indent=2), encoding='utf-8')
        blocks.append(f'**Decision (pre-registered rule): {solver}** '
                      f'({sum(ok)} of {len(ok)} FMPE checkpoints pass). Written to {DECISION.name}.')
    write(f'part1-{split}', blocks, records)


def part2_rows(run, solver, settings, split):
    """Per setting: metrics, calibration and the paired difference to scale 1.0 on this checkpoint."""
    base = load(result_stem(run, solver, 'scale1.0', split))
    rows = {}
    for s in settings:
        res = load(result_stem(run, solver, s, split))
        if res is None or base is None:
            continue
        m = flat(res[0])
        m.update(calib_fields(load_json(calibration_stem(run, solver, s, split))))
        c = None if s == 'scale1.0' else compare(base, res)
        m.update(d_err_post=c['err_post'] if c else None, d_pos=c['pos'] if c else None,
                 p_tail=tail_probability(s))
        rows[s] = m
    return rows


CALIB_HEADERS = ['marginal calib.', 'signed err.', 'joint calib.', 'signed err.', 'spread / GT', 'too narrow']
CALIB_KEYS = ['calib_marginal', 'calib_marginal_signed', 'calib_joint', 'calib_joint_signed', 'spread_ratio',
              'frac_too_narrow']


def table_part2(rows):
    out = []
    for s, m in rows.items():
        d, dp = m['d_err_post'], m['d_pos']
        out.append([s] + [m[k] for k in METRIC_KEYS] + [m.get(k) for k in CALIB_KEYS] +
                   [pm(d) if d else '–', verdict(d) if d else 'reference',
                    pm(dp) if dp else '–', m['p_tail']])
    return out


PART2_HEADERS = (['setting'] + METRIC_HEADERS + CALIB_HEADERS +
                 ['Δ Err_post vs 1.0 (paired)', 'verdict', 'Δ median pos. vs 1.0', f'P(norm x(0) > {TAIL_RADIUS:g})'])


def record_of(run, split, s, m):
    r = {'split': split, 'run': run, 'family': family_of(run), 'task': task_of(run), 'seed': seed_of(run),
         'setting': s, **{k: v for k, v in m.items() if k not in ('d_err_post', 'd_pos')}}
    for k in ('d_err_post', 'd_pos'):
        if m.get(k):
            r[f'{k}_mean'], r[f'{k}_se'] = m[k]['mean'], m[k]['se']
    return r


def part2_val(solver):
    blocks = [f'## Part 2, validation: latent settings at {solver}, seed-0 checkpoints, evaluation seed 0']
    records, selection, missing = [], {}, []
    for run in SEED0:
        rows = part2_rows(run, solver, list(LATENTS), 'val')
        if len(rows) < len(LATENTS) or any('calib_marginal' not in m for m in rows.values()):
            missing.append(run)
        blocks.append(f'### {LABEL[family_of(run)]}, {task_of(run)}, seed {seed_of(run)}')
        blocks.append(md_table(PART2_HEADERS, table_part2(rows)))
        records += [record_of(run, 'val', s, m) for s, m in rows.items()]
        if run not in missing:
            selection[f'{family_of(run)}|{task_of(run)}'] = select_setting(rows)
    tails = []
    for run in SEED0:
        t = load_json(tail_stem(run, solver)) if family_of(run) == 'fmpe' else None
        if t is not None:
            r = t['runs'][run]
            tails.append([run, t['n'], t['tail_probability'], r['n_nonfinite'], r['rate'],
                          r['n_finite_but_abs_gt_10rad']])
    if tails:
        blocks.append(f'Tail stress test: x(0) drawn with norm > {TAIL_RADIUS:g}, {solver}.')
        blocks.append(md_table(['checkpoint', 'draws', 'P(norm x(0) > r) at scale 1', 'non-finite', 'rate',
                                'finite, any joint >10 rad'], tails))
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    else:
        SELECTION.write_text(json.dumps({'solver': solver, 'groups': selection, 'rule': select_setting.__doc__},
                                        indent=2), encoding='utf-8')
        blocks.append('**Selection (pre-registered rule)**, written to ' + SELECTION.name + ':')
        blocks.append(md_table(['model', 'task', 'chosen (Err_post)', 'best success 1 mm/1°', 'run on test'],
                               [[LABEL[k.split('|')[0]], k.split('|')[1], v['chosen'], v['success_best'],
                                 ', '.join(v['test_settings']) or 'nothing new'] for k, v in selection.items()]))
    write('part2-val', blocks, records)


def part2_test(solver):
    selection = json.loads(SELECTION.read_text(encoding='utf-8'))
    blocks = [f'## Part 2, test: chosen latent settings at {solver}, evaluation seed 0']
    records = []
    for key, sel in selection['groups'].items():
        family, task = key.split('|')
        settings = ['scale1.0', *sel['test_settings']]
        per_seed = {}
        for run in checkpoints(family, task):
            rows = part2_rows(run, solver, settings, 'test')
            per_seed[run] = rows
            blocks.append(f'### {LABEL[family]}, {task}, seed {seed_of(run)}')
            blocks.append(md_table(PART2_HEADERS, table_part2(rows)))
            records += [record_of(run, 'test', s, m) for s, m in rows.items()]
        if len(per_seed) > 1:
            summary = []
            for s in settings:
                vals = [per_seed[r][s] for r in per_seed if s in per_seed[r]]
                if len(vals) == len(per_seed):
                    summary.append([s] + [f"{np.mean([v[k] for v in vals]):.4g} ± {np.std([v[k] for v in vals], ddof=1):.2g}"
                                          for k in ('err_post', 'pos_median_mm', 'success_1mm_1deg',
                                                    'joint_limit_violation', 'coverage_mean')])
            blocks.append(f'{LABEL[family]}, {task}: mean ± standard deviation over the {len(per_seed)} seeds')
            blocks.append(md_table(['setting', 'Err_post', 'pos. median (mm)', 'success 1 mm/1°',
                                    'joint-limit viol.', 'coverage'], summary))
    write('part2-test', blocks, records)


# ---------------------------------------------------------------- Part 3: fine-tuning

FT_KEYS = ['val_loss_before', 'val_loss_after', 'train_seconds', 'data_seconds', 'val_loss_logged_by_run',
           'fresh_data_seconds']
FT_HEADERS = ['val loss before', 'val loss after', 'fine-tune time (s)']


def ft_fields(ft):
    """Validation loss before / after and the one-off time, from experiments/runs/<ft>/summary.json."""
    p = RUNS / ft / 'summary.json'
    s = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    return {k: s.get(k) for k in FT_KEYS if k != 'fresh_data_seconds' or k in s}  # Part 3 tables unchanged


def select_finetune(rows):
    """Part 3 rule on one task's FMPE seed-0 checkpoint. rows: {(epochs, lr): {'err_post', 'd_err_post'
    (paired difference to the checkpoint)}}. The grid setting with the lowest validation Err_post is chosen
    (ties: fewer epochs, then the lower lr) and run on test for all four checkpoints of the task, whether or
    not it beats the checkpoint. beats_checkpoint: its Err_post is lower than the checkpoint's by more than
    2 standard errors (paired)."""
    epochs, lr = min(rows, key=lambda k: (rows[k]['err_post'], k[0], k[1]))
    d = rows[(epochs, lr)]['d_err_post']
    return {'epochs': int(epochs), 'lr': float(lr), 'beats_checkpoint': bool(d['counts'] and d['mean'] < 0),
            'd_err_post_mean': d['mean'], 'd_err_post_se': d['se']}


def select_fresh(rows):
    """Part 3b rule (fine-tuning on new data) on one task's FMPE seed-0 checkpoint. rows: {(epochs, lr):
    {'err_post', 'd_err_post', 'd_pos'} (paired differences to the checkpoint)}. A setting passes if its
    Err_post is lower than the checkpoint's by more than 2 standard errors and its median position error is
    not higher by more than 2 standard errors. Of the passing settings the lowest Err_post wins (ties: the
    lower lr). A task with a passing setting runs it on test on all four checkpoints; otherwise it stops at
    validation (passes: false; epochs and lr then name the lowest-Err_post setting, for the record)."""
    def ok(r):
        return (r['d_err_post']['counts'] and r['d_err_post']['mean'] < 0
                and not (r['d_pos']['counts'] and r['d_pos']['mean'] > 0))
    passing = {k: r for k, r in rows.items() if ok(r)}
    pool = passing or rows
    epochs, lr = min(pool, key=lambda k: (pool[k]['err_post'], k[1], k[0]))
    r = rows[(epochs, lr)]
    return {'epochs': int(epochs), 'lr': float(lr), 'passes': bool(passing),
            'd_err_post_mean': r['d_err_post']['mean'], 'd_err_post_se': r['d_err_post']['se'],
            'd_pos_mean': r['d_pos']['mean'], 'd_pos_se': r['d_pos']['se']}


def diff_fields(c):
    return {f'd_{k}_{v}': c[k][v] for k in ('err_post', 'pos', 'ang') for v in ('mean', 'se')}


DIFF_HEADERS = ['Δ Err_post (paired)', 'verdict', 'Δ median pos. (mm)', 'verdict', 'Δ median rot./axis (°)',
                'verdict']


def diff_cells(c):
    return [pm(c['err_post']), verdict(c['err_post']), pm(c['pos']), verdict(c['pos']), pm(c['ang']),
            verdict(c['ang'])]


def part3_grid(solver):
    blocks = [f'## Part 3, validation: fine-tuning grid on the FMPE seed-0 checkpoints, {solver}, evaluation seed 0',
              'Fine-tuning (experiments/finetune_fmpe.py): Adam, 1 epoch at lr 0 (fills its state; weights '
              'unchanged), then cosine from the start lr to 0; the run\'s loss, data, batch, weight decay and '
              'clip. "val loss" is the flow-matching loss on the run\'s 20k validation pairs with the training '
              'script\'s fixed noise. "checkpoint" is the Part 1 validation result. Differences are fine-tuned − '
              'checkpoint, per pose, mean ± standard error.']
    records, selection, missing = [], {}, []
    for task in TASKS:
        run = checkpoints('fmpe', task)[0]
        base = load(result_stem(run, solver, 'scale1.0', 'val'))
        if base is None:
            missing.append(run)
            continue
        mb = flat(base[0])
        table = [['checkpoint', '–', '–'] + [mb[k] for k in METRIC_KEYS] + [None] * len(FT_HEADERS)
                 + ['–', 'reference'] + ['–'] * 4]
        records.append({'split': 'val', 'run': run, 'task': task, 'seed': 0, 'epochs': 0, 'lr': None, **mb})
        rows = {}
        for epochs in FT_EPOCHS:
            for lr in FT_LRS:
                ft = finetune_name(run, epochs, lr)
                res = load(result_stem(ft, solver, 'scale1.0', 'val'))
                if res is None:
                    missing.append(ft)
                    continue
                m = {**flat(res[0]), **ft_fields(ft)}
                c = compare(base, res)
                rows[(epochs, lr)] = {**m, 'd_err_post': c['err_post']}
                table.append([ft, epochs, f'{lr:g}'] + [m[k] for k in METRIC_KEYS]
                             + [m['val_loss_before'], m['val_loss_after'], m['train_seconds']] + diff_cells(c))
                records.append({'split': 'val', 'run': ft, 'task': task, 'seed': 0, 'epochs': epochs, 'lr': lr,
                                **m, **diff_fields(c)})
        blocks.append(f'### {LABEL["fmpe"]}, {task}, seed 0')
        blocks.append(md_table(['run', 'epochs', 'start lr'] + METRIC_HEADERS + FT_HEADERS + DIFF_HEADERS, table))
        if len(rows) == len(FT_EPOCHS) * len(FT_LRS):
            selection[task] = select_finetune(rows)
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    else:
        SELECTION3.write_text(json.dumps({'solver': solver, 'tasks': selection, 'rule': select_finetune.__doc__},
                                         indent=2), encoding='utf-8')
        blocks.append('**Selection (pre-registered rule)**, written to ' + SELECTION3.name + ':')
        blocks.append(md_table(['task', 'epochs', 'start lr', 'Δ Err_post vs checkpoint (paired)',
                                'beats the checkpoint'],
                               [[t, s['epochs'], f"{s['lr']:g}",
                                 pm({'mean': s['d_err_post_mean'], 'se': s['d_err_post_se']}), s['beats_checkpoint']]
                                for t, s in selection.items()]))
    write('part3-grid', blocks, records)


def part3b_val(solver):
    blocks = [f'## Part 3b, validation: fine-tuning on new data, FMPE seed-0 checkpoints, {solver}, evaluation seed 0',
              'Post hoc, after Part 3. As the Part 3 grid, except that each fine-tuning epoch trains on a new '
              'training set of the run\'s size (data seed 100 + epoch); the lr-0 fill, the validation loss and '
              'the normalisation stay the run\'s own. "own data" is the Part 3 grid run with the same schedule '
              '(the control). Differences are fine-tuned − checkpoint (the Part 1 validation result), per pose, '
              'mean ± standard error; the last two columns compare new data with own data. Fine-tune time '
              'includes drawing the new data.']
    records, selection, missing = [], {}, []
    for task in TASKS:
        run = checkpoints('fmpe', task)[0]
        base = load(result_stem(run, solver, 'scale1.0', 'val'))
        if base is None:
            missing.append(run)
            continue
        mb = flat(base[0])
        table = [['checkpoint', '–', '–', '–'] + [mb[k] for k in METRIC_KEYS] + [None] * len(FT_HEADERS)
                 + ['–', 'reference'] + ['–'] * 4 + ['–', '–']]
        records.append({'split': 'val', 'run': run, 'task': task, 'seed': 0, 'epochs': 0, 'lr': None,
                        'data': None, **mb})
        rows = {}
        for epochs, lr in FRESH_SETTINGS:
            own = load(result_stem(finetune_name(run, epochs, lr), solver, 'scale1.0', 'val'))
            for data, ft in (('own', finetune_name(run, epochs, lr)), ('new', finetune_name(run, epochs, lr, fresh=True))):
                res = own if data == 'own' else load(result_stem(ft, solver, 'scale1.0', 'val'))
                if res is None:
                    missing.append(ft)
                    continue
                m = {**flat(res[0]), **ft_fields(ft)}
                c = compare(base, res)
                vs_own = compare(own, res) if (data == 'new' and own is not None) else None
                if data == 'new':
                    rows[(epochs, lr)] = {'err_post': m['err_post'], 'd_err_post': c['err_post'], 'd_pos': c['pos']}
                table.append([ft, data, epochs, f'{lr:g}'] + [m[k] for k in METRIC_KEYS]
                             + [m['val_loss_before'], m['val_loss_after'], m['train_seconds']] + diff_cells(c)
                             + ([pm(vs_own['err_post']), pm(vs_own['pos'])] if vs_own else ['–', '–']))
                records.append({'split': 'val', 'run': ft, 'task': task, 'seed': 0, 'epochs': epochs, 'lr': lr,
                                'data': data, **m, **diff_fields(c),
                                **({f'vs_own_{k}_{v}': vs_own[k][v] for k in ('err_post', 'pos') for v in ('mean', 'se')}
                                   if vs_own else {})})
        blocks.append(f'### {LABEL["fmpe"]}, {task}, seed 0')
        blocks.append(md_table(['run', 'data', 'epochs', 'start lr'] + METRIC_HEADERS + FT_HEADERS + DIFF_HEADERS
                               + ['Δ Err_post, new − own data', 'Δ median pos., new − own (mm)'], table))
        if len(rows) == len(FRESH_SETTINGS):
            selection[task] = select_fresh(rows)
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    else:
        SELECTION3B.write_text(json.dumps({'solver': solver, 'tasks': selection, 'rule': select_fresh.__doc__},
                                          indent=2), encoding='utf-8')
        blocks.append('**Rule (written before the runs)**, result written to ' + SELECTION3B.name + ':')
        blocks.append(md_table(['task', 'epochs', 'start lr', 'Δ Err_post vs checkpoint', 'Δ median pos. (mm)',
                                'passes → test'],
                               [[t, s['epochs'], f"{s['lr']:g}", pm({'mean': s['d_err_post_mean'], 'se': s['d_err_post_se']}),
                                 pm({'mean': s['d_pos_mean'], 'se': s['d_pos_se']}), s['passes']]
                                for t, s in selection.items()]))
    write('part3b-val', blocks, records)


def part3_test(solver, stage='part3-test'):
    """Part 3 (the grid's setting, own data) or Part 3b (the passing setting, new data) on test."""
    fresh = stage == 'part3b-test'
    path = SELECTION3B if fresh else SELECTION3
    selection = json.loads(path.read_text(encoding='utf-8'))
    if selection['solver'] != solver:
        raise SystemExit(f"the Part 3{'b' if fresh else ''} selection was made at {selection['solver']}, not {solver}")
    title = 'Part 3b, test: fine-tuned on new data vs checkpoint' if fresh else 'Part 3, test: fine-tuned vs checkpoint'
    blocks = [f'## {title}, {solver}, evaluation seed 0',
              '"before" is the checkpoint\'s Part 1 test result: same solver, same machine, same poses and x(0) '
              'draws. Differences are after − before, per pose, mean ± standard error; criterion: tie if '
              '|Δ mean Err_post| < 5e-4. Sampling time per sample does not change; the extra cost is the one-off '
              'fine-tuning time (lr-0 fill epoch included, data rebuild not'
              + ('; drawing the new data included).' if fresh else ').')]
    records, missing = [], []
    for task in TASKS:
        sel = selection['tasks'][task]
        epochs, lr = sel['epochs'], sel['lr']
        if fresh and not sel['passes']:
            blocks.append(f'### {task}: no setting passed on validation; not run on test')
            continue
        blocks.append(f'### {task}: {epochs} epoch(s), start lr {lr:g}' + (
            ', new data every epoch (passed on validation)' if fresh else
            f' (on validation it {"beats" if sel["beats_checkpoint"] else "does not beat"} the checkpoint)'))
        metric_rows, diff_rows, fmpe = [], [], {}
        for family in FAMILIES:
            for run in checkpoints(family, task):
                ft = finetune_name(run, epochs, lr, fresh=fresh)
                before = load(result_stem(run, solver, 'scale1.0', 'test'))
                after = load(result_stem(ft, solver, 'scale1.0', 'test'))
                if before is None or after is None:
                    missing.append(run if before is None else ft)
                    continue
                mb, ma = flat(before[0]), {**flat(after[0]), **ft_fields(ft)}
                c = compare(before, after)
                d_mean = ma['err_post'] - mb['err_post']
                if family == 'fmpe':
                    fmpe[run] = (mb, ma)
                for state, m in (('before', mb), ('after', ma)):
                    metric_rows.append([LABEL[family], seed_of(run), state] + [m[k] for k in METRIC_KEYS])
                diff_rows.append([LABEL[family], seed_of(run), d_mean, criterion_verdict(d_mean)] + diff_cells(c)
                                 + [ma['val_loss_before'], ma['val_loss_after'], ma['train_seconds']])
                common = {'split': 'test', 'family': family, 'task': task, 'seed': seed_of(run)}
                records.append({**common, 'run': run, 'state': 'before', **mb})
                records.append({**common, 'run': ft, 'state': 'after', 'epochs': epochs, 'lr': lr, **ma,
                                'd_err_post_mean_of_means': d_mean, 'criterion': criterion_verdict(d_mean),
                                **diff_fields(c)})
        blocks.append(md_table(['model', 'seed', 'state'] + METRIC_HEADERS, metric_rows))
        blocks.append(md_table(['model', 'seed', 'Δ mean Err_post', 'criterion'] + DIFF_HEADERS + FT_HEADERS,
                               diff_rows))
        if len(fmpe) == 3:
            keys = ('err_post', 'pos_median_mm', 'success_1mm_1deg', 'joint_limit_violation', 'coverage_mean')
            summary = [[state] + [f'{np.mean([v[i][k] for v in fmpe.values()]):.4g} ± '
                                  f'{np.std([v[i][k] for v in fmpe.values()], ddof=1):.2g}' for k in keys]
                       for i, state in enumerate(('before', 'after'))]
            blocks.append(f'{LABEL["fmpe"]}, {task}: mean ± standard deviation over the 3 seeds')
            blocks.append(md_table(['state', 'Err_post', 'pos. median (mm)', 'success 1 mm/1°',
                                    'joint-limit viol.', 'coverage'], summary))
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    write(stage, blocks, records)


# ---------------------------------------------------------------- Part 3c: refinement of the samples

C_KEYS = ('err_post', 'resim', 'pos', 'ang', 'succ1', 'succ10', 'viol', 'cov')
C_LOWER_IS_BETTER = {'err_post': True, 'resim': True, 'pos': True, 'ang': True, 'succ1': False, 'succ10': False,
                     'viol': True, 'cov': False}
C_HEADERS = ['Err_post', 'Err_resim', 'pos. median (mm)', 'pos. p95 (mm)', 'rot./axis median (°)',
             'rot./axis p95 (°)', 'success 1 mm/1°', 'success 10 mm/5°', 'joint-limit viol.', 'coverage',
             'refinement s per 10⁶', 'total s per 10⁶']
C_METRICS = ['err_post', 'err_resim', 'pos_median_mm', 'pos_p95_mm', 'ang_median_deg', 'ang_p95_deg',
             'success_1mm_1deg', 'success_10mm_5deg', 'joint_limit_violation', 'coverage_mean',
             'refine_seconds_per_1e6', 'seconds_per_1e6']


def flat3c(summary):
    n = summary['n_conditions'] * summary['n_samples']
    return {**flat(summary), 'refine_seconds_per_1e6': summary.get('refine_seconds', 0.0) / n * 1e6,
            'sampling_seconds_per_1e6': summary.get('sampling_seconds', summary['inference_seconds']) / n * 1e6}


def per_pose3c(arrays):
    return {**per_pose(arrays), 'resim': arrays['err_resim'], 'succ1': arrays['success_1mm_1deg'],
            'succ10': arrays['success_10mm_5deg'], 'viol': arrays['joint_limit_violation'],
            'cov': arrays['coverage']}


def compare3c(base, other):
    """Paired per-pose differences other - base of the Part 3c metrics (same poses asserted)."""
    pb, po = per_pose3c(base[1]), per_pose3c(other[1])
    if pb['y_star'].shape != po['y_star'].shape or not np.allclose(pb['y_star'], po['y_star']):
        raise ValueError('the two results do not score the same poses')
    return {k: paired(pb[k], po[k]) for k in C_KEYS}


def diff3c_fields(c, prefix='d'):
    return {f'{prefix}_{k}_{v}': c[k][v] for k in C_KEYS for v in ('mean', 'se')}


def cell3c(d, key):
    return f"{pm(d)} ({verdict(d, C_LOWER_IS_BETTER[key])})"


def select_refinement(rows):
    """Part 3c rule on one task's FMPE seed-0 checkpoint (validation). rows: {(steps, damping): {'success':
    success at 1 mm / 1 degree, 'per_pose': its per-pose fractions}}. The setting with the highest success is
    the reference. Every setting whose success is lower than the reference's by at most 2 standard errors
    (paired per pose) ties with it. Of the tied settings the fewest steps win, then the smaller damping. The
    chosen setting, and clamp, run on test on all eight checkpoints of the task (4 from Task 1, 4 from Part
    3b)."""
    ref = max(rows, key=lambda k: (rows[k]['success'], -k[0], -k[1]))
    tied = []
    for key, r in rows.items():
        d = paired(rows[ref]['per_pose'], r['per_pose'])  # setting - reference
        if key == ref or -d['mean'] <= Z * d['se']:
            tied.append(key)
    steps, damping = min(tied)
    d = paired(rows[ref]['per_pose'], rows[(steps, damping)]['per_pose'])
    return {'steps': int(steps), 'damping': float(damping), 'success_1mm_1deg': rows[(steps, damping)]['success'],
            'reference': {'steps': int(ref[0]), 'damping': float(ref[1]), 'success_1mm_1deg': rows[ref]['success']},
            'd_success_vs_reference': d, 'tied': [[int(k), float(l)] for k, l in sorted(tied)]}


def raw_check_line(run, summary):
    c = summary.get('raw_check')
    if not c or not c.get('found'):
        return f'{run}: no reference result to check the raw samples against'
    ep = (f"Err_post {c['max_abs_diff_err_post_per_pose']:.2g}, " if 'max_abs_diff_err_post_per_pose' in c
          else '(quick check, Err_post not rescored) ')
    return (f"{run}: raw vs {c['reference']}: largest per-pose difference {ep}"
            f"median position {c['max_abs_diff_pos_median_per_pose_mm']:.2g} mm; success 1 mm/1° "
            f"{c['diff_success_1mm_1deg']:+.2g}")


def variant_label(v):
    return {'_raw': 'raw', '_clamp': 'clamp'}.get(v, 'DLS')


def part3c_val(solver):
    blocks = [f'## Part 3c, validation: refinement of the samples, FMPE seed 0, {solver}, evaluation seed 0',
              'All variants score the same samples. Differences are variant − raw, per pose, mean ± standard '
              'error (better/worse: beyond 2 standard errors). Times are per 10⁶ samples; "total" adds the '
              'sampling time of this run.']
    records, missing, selection = [], [], {}
    for task in TASKS:
        run = checkpoints('fmpe', task)[0]
        raw = load(refine_stem(run, solver, refine_tag(raw=True), 'val'))
        if raw is None:
            missing.append(f'{run} (raw)')
            continue
        blocks.append(f'### {LABEL["fmpe"]}, {task}, seed 0')
        blocks.append(raw_check_line(run, raw[0]))
        table, rows = [], {}
        variants = [(refine_tag(raw=True), None, None), (refine_tag(), None, None)] + \
                   [(refine_tag(k, lam), k, lam) for lam in DLS_DAMPINGS for k in DLS_STEPS]
        for v, k, lam in variants:
            res = raw if v == '_raw' else load(refine_stem(run, solver, v, 'val'))
            if res is None:
                missing.append(f'{run}{v}')
                continue
            m = flat3c(res[0])
            c = compare3c(raw, res)
            table.append([variant_label(v), k, lam] + [m[key] for key in C_METRICS]
                         + [cell3c(c['succ1'], 'succ1'), cell3c(c['err_post'], 'err_post'), cell3c(c['pos'], 'pos')])
            records.append({'split': 'val', 'family': 'fmpe', 'task': task, 'seed': 0, 'run': run,
                            'variant': variant_label(v), 'steps': k, 'damping': lam, **m, **diff3c_fields(c)})
            if k is not None:
                rows[(k, lam)] = {'success': m['success_1mm_1deg'], 'per_pose': res[1]['success_1mm_1deg']}
        blocks.append(md_table(['variant', 'steps', 'λ'] + C_HEADERS
                               + ['Δ success 1 mm/1°', 'Δ Err_post', 'Δ median pos. (mm)'], table))
        if len(rows) == len(DLS_STEPS) * len(DLS_DAMPINGS):
            selection[task] = select_refinement(rows)
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    else:
        SELECTION3C.write_text(json.dumps({'solver': solver, 'tasks': selection, 'rule': select_refinement.__doc__},
                                          indent=2), encoding='utf-8')
        blocks.append('**Rule (written before the runs)**, result written to ' + SELECTION3C.name + ':')
        blocks.append(md_table(['task', 'highest success (steps, λ)', 'success', 'chosen (steps, λ)', 'success',
                                'Δ vs highest', 'tied settings'],
                               [[t, f"{s['reference']['steps']}, {s['reference']['damping']:g}",
                                 s['reference']['success_1mm_1deg'], f"{s['steps']}, {s['damping']:g}",
                                 s['success_1mm_1deg'], pm(s['d_success_vs_reference']), len(s['tied'])]
                                for t, s in selection.items()]))
    write('part3c-val', blocks, records)


def part3c_test(solver):
    selection = json.loads(SELECTION3C.read_text(encoding='utf-8'))
    if selection['solver'] != solver:
        raise SystemExit(f"the Part 3c selection was made at {selection['solver']}, not {solver}")
    blocks = [f'## Part 3c, test: refinement of the samples, {solver}, evaluation seed 0',
              'Each model\'s variants score the same samples; its raw samples are those of its Part 1 (Task 1 '
              'checkpoints) or Part 3b (fine-tunes) test result. Differences are per pose, mean ± standard error '
              '(better/worse: beyond 2 standard errors). Times are per 10⁶ samples.']
    records, missing = [], []
    for task in TASKS:
        sel = selection['tasks'][task]
        steps, damping = sel['steps'], sel['damping']
        dls_v = refine_tag(steps, damping)
        blocks.append(f'### {task}: DLS {steps} step(s), λ = {damping:g}, and clamp')
        base_runs = [r for f in FAMILIES for r in checkpoints(f, task)]
        fresh = dict(zip(base_runs, fresh_runs(task, SELECTION3B))) if SELECTION3B.exists() else {}
        metric_rows, diff_rows, checks, loaded = [], [], [], {}
        for run in base_runs + list(fresh.values()):
            origin = 'Part 3b' if run in fresh.values() else 'Task 1'
            res = {v: load(refine_stem(run, solver, v, 'test')) for v in ('_raw', '_clamp', dls_v)}
            if any(r is None for r in res.values()):
                missing.append(run)
                continue
            loaded[run] = res
            checks.append(raw_check_line(run, res['_raw'][0]))
            family = family_of(run)
            for v, r in res.items():
                m = flat3c(r[0])
                metric_rows.append([LABEL[family], seed_of(run), origin, variant_label(v)] + [m[k] for k in C_METRICS])
                rec = {'split': 'test', 'family': family, 'task': task, 'seed': seed_of(run), 'run': run,
                       'origin': origin, 'variant': variant_label(v), 'steps': steps if v == dls_v else None,
                       'damping': damping if v == dls_v else None, **m}
                if v != '_raw':
                    c = compare3c(res['_raw'], r)
                    rec.update(diff3c_fields(c))
                    diff_rows.append([LABEL[family], seed_of(run), origin, variant_label(v)]
                                     + [cell3c(c[k], k) for k in C_KEYS])
                records.append(rec)
        blocks.append('\n'.join(f'- {line}' for line in checks))
        blocks.append(md_table(['model', 'seed', 'checkpoint', 'variant'] + C_HEADERS, metric_rows))
        blocks.append('Variant − raw, paired per pose:')
        blocks.append(md_table(['model', 'seed', 'checkpoint', 'variant', 'Δ Err_post', 'Δ Err_resim',
                                'Δ median pos. (mm)', 'Δ median rot./axis (°)', 'Δ success 1 mm/1°',
                                'Δ success 10 mm/5°', 'Δ joint-limit viol.', 'Δ coverage'], diff_rows))
        cross = []
        for run, ft in fresh.items():
            if run not in loaded or ft not in loaded:
                continue
            row = [LABEL[family_of(run)], seed_of(run)]
            rec = {'split': 'test', 'family': family_of(run), 'task': task, 'seed': seed_of(run), 'run': ft,
                   'origin': 'Part 3b − Task 1', 'variant': 'cross'}
            for v in ('_raw', '_clamp', dls_v):
                c = compare3c(loaded[run][v], loaded[ft][v])
                row += [cell3c(c['succ10'], 'succ10'), cell3c(c['err_post'], 'err_post')]
                rec.update(diff3c_fields(c, f'd3b_{variant_label(v)}'))
            records.append(rec)
            cross.append(row)
        if cross:
            blocks.append('Part 3b fine-tune − its Task 1 checkpoint, each with the same variant (paired per pose):')
            blocks.append(md_table(['model', 'seed', 'raw: Δ success 10 mm/5°', 'raw: Δ Err_post',
                                    'clamp: Δ success 10 mm/5°', 'clamp: Δ Err_post',
                                    'DLS: Δ success 10 mm/5°', 'DLS: Δ Err_post'], cross))
        fmpe = [r for r in loaded if family_of(r) == 'fmpe']
        summary = []
        for origin, runs in (('Task 1', [r for r in fmpe if r not in fresh.values()]),
                             ('Part 3b', [r for r in fmpe if r in fresh.values()])):
            if len(runs) != 3:
                continue
            for v in ('_raw', '_clamp', dls_v):
                ms = [flat3c(loaded[r][v][0]) for r in runs]
                summary.append([origin, variant_label(v)] + [
                    f'{np.mean([m[k] for m in ms]):.4g} ± {np.std([m[k] for m in ms], ddof=1):.2g}'
                    for k in ('err_post', 'pos_median_mm', 'success_1mm_1deg', 'success_10mm_5deg',
                              'joint_limit_violation', 'coverage_mean')])
        if summary:
            blocks.append(f'{LABEL["fmpe"]}, {task}: mean ± standard deviation over the 3 seeds')
            blocks.append(md_table(['checkpoint', 'variant', 'Err_post', 'pos. median (mm)', 'success 1 mm/1°',
                                    'success 10 mm/5°', 'joint-limit viol.', 'coverage'], summary))
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    write('part3c-test', blocks, records)


# ---------------------------------------------------------------- Part 3d: beyond the chosen refinement

def midpoint_passes(c):
    """Part 3d (a) rule. c: paired differences (midpoint x 32 + DLS) - (Euler x 64 + DLS), compare3c. Passes
    if Err_post is lower by more than 2 standard errors and success at 1 mm / 1 deg is not lower by more
    than 2 standard errors."""
    e, s = c['err_post'], c['succ1']
    return bool(e['counts'] and e['mean'] < 0 and not (s['counts'] and s['mean'] < 0))


def refinement_passes(c):
    """Part 3d (c): a candidate passes if its success at 1 mm / 1 deg is higher than the reference's by more
    than 2 standard errors and its Err_post is not higher by more than 2 standard errors."""
    e, s = c['succ1'], c['err_post']
    return bool(e['counts'] and e['mean'] > 0 and not (s['counts'] and s['mean'] > 0))


def choose_refinement(c_dls, c_lm, c_lm_vs_dls):
    """Part 3d (c) rule. c_dls, c_lm: DLS 30 and LM 30 - the reference DLS; c_lm_vs_dls: LM 30 - DLS 30
    (paired). If both pass, LM 30 only if its success is higher than DLS 30's by more than 2 standard
    errors, else DLS 30 (the simpler one); if one passes, that one; else none (the reference stays)."""
    dls_ok, lm_ok = refinement_passes(c_dls), refinement_passes(c_lm)
    if dls_ok and lm_ok:
        s = c_lm_vs_dls['succ1']
        return 'LM 30' if s['counts'] and s['mean'] > 0 else 'DLS 30'
    return 'LM 30' if lm_ok else 'DLS 30' if dls_ok else None


def part3d_val(solver):
    sel3c = json.loads(SELECTION3C.read_text(encoding='utf-8'))
    if sel3c['solver'] != solver:
        raise SystemExit(f"the Part 3c selection was made at {sel3c['solver']}, not {solver}")
    blocks = [f'## Part 3d, validation: beyond the Part 3c refinement, FMPE seed 0, evaluation seed 0',
              'Reference: the Part 3c choice (Euler × 64, DLS with the chosen steps and λ). Differences are '
              'variant − reference, per pose, mean ± standard error (better/worse: beyond 2 standard errors). Times '
              'are per 10⁶ samples.']
    records, missing, selection = [], [], {}
    keys = ('err_post', 'err_resim', 'pos_median_mm', 'pos_p95_mm', 'ang_median_deg', 'success_1mm_1deg',
            'success_10mm_5deg', 'joint_limit_violation', 'coverage_mean', 'refine_seconds_per_1e6')
    for task in TASKS:
        run = checkpoints('fmpe', task)[0]
        k, lam = sel3c['tasks'][task]['steps'], sel3c['tasks'][task]['damping']
        ref_label = f'Euler × 64 + DLS {k} (reference)'
        items = [('Euler × 64, raw', solver, refine_tag(raw=True)), (ref_label, solver, refine_tag(k, lam)),
                 ('midpoint × 32, raw', MIDPOINT, refine_tag(raw=True)),
                 (f'midpoint × 32 + DLS {k}', MIDPOINT, refine_tag(k, lam)),
                 (f'Euler × 64 + DLS {DLS_MORE}', solver, refine_tag(DLS_MORE, lam))] + \
                [(f'Euler × 64 + LM {s}', solver, lm_tag(s, LM_DAMPING)) for s in LM_STEPS]
        loaded = {}
        for label, sv, v in items:
            res = load(refine_stem(run, sv, v, 'val'))
            if res is None:
                missing.append(f'{task}: {label}')
            else:
                loaded[label] = res
        if ref_label not in loaded:
            continue
        ref = loaded[ref_label]
        blocks.append(f'### {LABEL["fmpe"]}, {task}, seed 0')
        if 'midpoint × 32, raw' in loaded:
            blocks.append(raw_check_line(run, loaded['midpoint × 32, raw'][0]))
        table, comps = [], {}
        for label, sv, v in items:
            if label not in loaded:
                continue
            m = flat3c(loaded[label][0])
            c = None if label == ref_label else compare3c(ref, loaded[label])
            comps[label] = c
            table.append([label] + [m[key] for key in keys] + (
                ['–'] * 4 if c is None else [cell3c(c['err_post'], 'err_post'), criterion_verdict(c['err_post']['mean']),
                                             cell3c(c['succ1'], 'succ1'), cell3c(c['succ10'], 'succ10')]))
            records.append({'split': 'val', 'family': 'fmpe', 'task': task, 'seed': 0, 'run': run, 'variant': label,
                            'solver': sv, **m, **(diff3c_fields(c) if c else {})})
        blocks.append(md_table(['variant', 'Err_post', 'Err_resim', 'pos. median (mm)', 'pos. p95 (mm)',
                                'rot./axis median (°)', 'success 1 mm/1°', 'success 10 mm/5°', 'joint-limit viol.',
                                'coverage', 'refinement s per 10⁶', 'Δ Err_post', 'tie rule (5 × 10⁻⁴)',
                                'Δ success 1 mm/1°', 'Δ success 10 mm/5°'], table))
        mid, d30, l30 = f'midpoint × 32 + DLS {k}', f'Euler × 64 + DLS {DLS_MORE}', f'Euler × 64 + LM {max(LM_STEPS)}'
        if all(x in loaded for x in (mid, d30, l30)):
            c_lm_vs_dls = compare3c(loaded[d30], loaded[l30])
            choice = choose_refinement(comps[d30], comps[l30], c_lm_vs_dls)
            selection[task] = {
                'reference': {'solver': solver, 'steps': k, 'damping': lam},
                'midpoint_dls': {'passes': midpoint_passes(comps[mid]), 'd_err_post': comps[mid]['err_post'],
                                 'd_success_1mm_1deg': comps[mid]['succ1'],
                                 'tie_rule': criterion_verdict(comps[mid]['err_post']['mean'])},
                'dls30': {'passes': refinement_passes(comps[d30]), 'd_success_1mm_1deg': comps[d30]['succ1'],
                          'd_err_post': comps[d30]['err_post']},
                'lm30': {'passes': refinement_passes(comps[l30]), 'd_success_1mm_1deg': comps[l30]['succ1'],
                         'd_err_post': comps[l30]['err_post'], 'd_success_vs_dls30': c_lm_vs_dls['succ1']},
                'refinement_choice': choice}
            blocks.append(f"LM {max(LM_STEPS)} − DLS {DLS_MORE}, paired: success 1 mm/1° "
                          f"{cell3c(c_lm_vs_dls['succ1'], 'succ1')}, Err_post {cell3c(c_lm_vs_dls['err_post'], 'err_post')}")
        diag_path = diagnosis_path(task)
        if diag_path.exists():
            dg = json.loads(diag_path.read_text(encoding='utf-8'))
            blocks.append(f"Diagnosis ({dg['n_samples']} samples): {dg['n_miss']} miss 1 mm/1° after DLS "
                          f"{dg['reference']['steps']} ({100 * dg['miss_fraction']:.2f} %). LM {dg['lm_iterations']} "
                          f"fixes {dg['lm_fixes']} of them and loses {dg['lm_breaks']} the DLS had.")
            blocks.append(md_table(['class', 'samples', '% of misses', '% of all samples', f"fixed by LM {dg['lm_iterations']}"],
                                   [[c['class'] + (f" ({c['n_ending_outside_the_limits']} end outside the limits)"
                                                   if 'n_ending_outside_the_limits' in c else ''),
                                     c['n'], f"{100 * c['frac_of_misses']:.1f}", f"{100 * c['frac_of_samples']:.2f}",
                                     c['fixed_by_lm']] for c in dg['classes']]))
            sv_m, sv_s = dg['smallest_singular_value']['misses'], dg['smallest_singular_value']['successes']
            rs = dg['raw_start']
            lines = []
            if sv_m:
                lines.append(f"smallest singular value of J_w: misses median {sv_m['median']:.3g} "
                             f"(< 0.01: {100 * sv_m['frac_below_0.01']:.1f} %), successes median {sv_s['median']:.3g} "
                             f"(< 0.01: {100 * sv_s['frac_below_0.01']:.1f} %)")
                lines.append(f"raw sample within 10 mm/5°: misses {100 * rs['misses']['within_10mm_5deg']:.1f} %, "
                             f"successes {100 * rs['successes']['within_10mm_5deg']:.1f} %; inside the limits: misses "
                             f"{100 * rs['misses']['inside_limits']:.1f} %, successes {100 * rs['successes']['inside_limits']:.1f} %")
            at = {j: v for j, v in dg['misses_at_limit_per_joint'].items() if v['lower'] or v['upper']}
            lines.append('misses at a limit, per joint: ' + (', '.join(f"{j} {v['lower']} lower / {v['upper']} upper"
                                                                      for j, v in at.items()) or 'none'))
            mp = dg['misses_per_pose']
            lines.append(f"misses spread over {mp['poses_with_any']} of {mp['n_poses']} poses (largest share in one "
                         f"pose {100 * mp['max']:.1f} %)")
            blocks.append('\n'.join(f'- {ln}' for ln in lines))
        else:
            missing.append(f'{task}: diagnosis')
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    if selection and len(selection) == len(TASKS):
        SELECTION3D.write_text(json.dumps({'solver': solver, 'tasks': selection, 'rules': {
            'midpoint': midpoint_passes.__doc__, 'refinement': choose_refinement.__doc__}}, indent=2), encoding='utf-8')
        blocks.append('**Rules (written before the runs)**, result written to ' + SELECTION3D.name + ':')
        blocks.append(md_table(['task', 'midpoint × 32 + DLS', 'tie rule', 'DLS 30', 'LM 30', 'to test'],
                               [[t, 'passes' if s['midpoint_dls']['passes'] else 'does not pass',
                                 s['midpoint_dls']['tie_rule'], 'passes' if s['dls30']['passes'] else 'does not pass',
                                 'passes' if s['lm30']['passes'] else 'does not pass',
                                 ', '.join(x for x in (['midpoint × 32 + DLS'] if s['midpoint_dls']['passes'] else [])
                                           + ([s['refinement_choice']] if s['refinement_choice'] else [])) or 'nothing']
                                for t, s in selection.items()]))
    write('part3d-val', blocks, records)


def part3d_test(solver):
    from experiments.run_fr3_task2 import choice_variant
    sel3c = json.loads(SELECTION3C.read_text(encoding='utf-8'))
    sel3d = json.loads(SELECTION3D.read_text(encoding='utf-8'))
    if sel3d['solver'] != solver:
        raise SystemExit(f"the Part 3d selection was made at {sel3d['solver']}, not {solver}")
    blocks = [f'## Part 3d, test: the refinement chosen on validation, {solver}, evaluation seed 0',
              'Each model\'s variants score the same samples: the raw samples of its Part 3c test result (checked '
              'per pose, not rescored). Differences are per pose, mean ± standard error (better/worse: beyond 2 '
              'standard errors). Times are per 10⁶ samples.']
    records, missing = [], []
    for task in TASKS:
        s3d = sel3d['tasks'][task]
        if s3d['refinement_choice'] is None:
            blocks.append(f'### {task}: nothing passed on validation; the Part 3c DLS stays')
            continue
        k, lam = sel3c['tasks'][task]['steps'], sel3c['tasks'][task]['damping']
        v_ref = refine_tag(k, lam)
        _, v_new = choice_variant(s3d['refinement_choice'], lam)
        new = s3d['refinement_choice']
        names = {'_raw': 'raw', v_ref: f'DLS {k}', v_new: new}
        blocks.append(f'### {task}: {new} against the Part 3c DLS {k} (λ = {lam:g})')
        base_runs = [r for f in FAMILIES for r in checkpoints(f, task)]
        fresh = dict(zip(base_runs, fresh_runs(task, SELECTION3B))) if SELECTION3B.exists() else {}
        metric_rows, diff_rows, checks, loaded = [], [], [], {}
        for run in base_runs + list(fresh.values()):
            origin = 'Part 3b' if run in fresh.values() else 'Task 1'
            res = {v: load(refine_stem(run, solver, v, 'test')) for v in names}
            if any(r is None for r in res.values()):
                missing.append(run)
                continue
            loaded[run] = res
            checks.append(raw_check_line(run, res[v_new][0]))
            family = family_of(run)
            for v, r in res.items():
                m = flat3c(r[0])
                metric_rows.append([LABEL[family], seed_of(run), origin, names[v]] + [m[key] for key in C_METRICS])
                rec = {'split': 'test', 'family': family, 'task': task, 'seed': seed_of(run), 'run': run,
                       'origin': origin, 'variant': names[v], **m}
                if v != '_raw':
                    rec.update(diff3c_fields(compare3c(res['_raw'], r)))
                if v == v_new:
                    c = compare3c(res[v_ref], r)
                    rec.update(diff3c_fields(c, 'dref'))
                    diff_rows.append([LABEL[family], seed_of(run), origin] + [cell3c(c[key], key) for key in C_KEYS])
                records.append(rec)
        blocks.append('\n'.join(f'- {line}' for line in checks))
        blocks.append(md_table(['model', 'seed', 'checkpoint', 'variant'] + C_HEADERS, metric_rows))
        blocks.append(f'{new} − DLS {k}, paired per pose:')
        blocks.append(md_table(['model', 'seed', 'checkpoint', 'Δ Err_post', 'Δ Err_resim', 'Δ median pos. (mm)',
                                'Δ median rot./axis (°)', 'Δ success 1 mm/1°', 'Δ success 10 mm/5°',
                                'Δ joint-limit viol.', 'Δ coverage'], diff_rows))
        cross = []
        for run, ft in fresh.items():
            if run not in loaded or ft not in loaded:
                continue
            row = [LABEL[family_of(run)], seed_of(run)]
            rec = {'split': 'test', 'family': family_of(run), 'task': task, 'seed': seed_of(run), 'run': ft,
                   'origin': 'Part 3b − Task 1', 'variant': 'cross'}
            for v in (v_ref, v_new):
                c = compare3c(loaded[run][v], loaded[ft][v])
                row += [cell3c(c['succ1'], 'succ1'), cell3c(c['succ10'], 'succ10'), cell3c(c['err_post'], 'err_post')]
                rec.update(diff3c_fields(c, 'd3b_' + ('DLS' if v == v_ref else 'new')))
            records.append(rec)
            cross.append(row)
        if cross:
            blocks.append('Part 3b fine-tune − its Task 1 checkpoint, each with the same refinement (paired per pose):')
            blocks.append(md_table(['model', 'seed'] + [f'{names[v]}: Δ {t}' for v in (v_ref, v_new)
                                                         for t in ('success 1 mm/1°', 'success 10 mm/5°', 'Err_post')],
                                   cross))
        fmpe = [r for r in loaded if family_of(r) == 'fmpe']
        summary = []
        for origin, runs in (('Task 1', [r for r in fmpe if r not in fresh.values()]),
                             ('Part 3b', [r for r in fmpe if r in fresh.values()])):
            if len(runs) != 3:
                continue
            for v in names:
                ms = [flat3c(loaded[r][v][0]) for r in runs]
                summary.append([origin, names[v]] + [
                    f'{np.mean([m[key] for m in ms]):.4g} ± {np.std([m[key] for m in ms], ddof=1):.2g}'
                    for key in ('err_post', 'success_1mm_1deg', 'success_10mm_5deg', 'coverage_mean',
                                'refine_seconds_per_1e6')])
        if summary:
            blocks.append(f'{LABEL["fmpe"]}, {task}: mean ± standard deviation over the 3 seeds')
            blocks.append(md_table(['checkpoint', 'variant', 'Err_post', 'success 1 mm/1°', 'success 10 mm/5°',
                                    'coverage', 'refinement s per 10⁶'], summary))
    if missing:
        blocks.append('Missing (not run yet): ' + ', '.join(missing))
    write('part3d-test', blocks, records)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['part1-val', 'part1-test', 'part2-val', 'part2-tail', 'part2-test',
                                     'part3-grid', 'part3-test', 'part3b-val', 'part3b-test', 'part3c-val',
                                     'part3c-test', 'part3d-val', 'part3d-test'])
    p.add_argument('--solver', default=None, help='Parts 2 and 3: default the Part 1 decision')
    args = p.parse_args(argv)
    if args.stage.startswith('part1'):
        part1(args.stage.split('-')[1])
        return
    solver = args.solver or (json.loads(DECISION.read_text(encoding='utf-8'))['solver'] if DECISION.exists() else None)
    if solver is None:
        p.error('no Part 1 decision yet; pass --solver')
    if args.stage in ('part2-val', 'part2-tail'):
        part2_val(solver)
    elif args.stage == 'part2-test':
        part2_test(solver)
    elif args.stage == 'part3-grid':
        part3_grid(solver)
    elif args.stage == 'part3b-val':
        part3b_val(solver)
    elif args.stage == 'part3c-val':
        part3c_val(solver)
    elif args.stage == 'part3c-test':
        if not SELECTION3C.exists():
            p.error(f'no selection yet ({SELECTION3C.name}); run the part3c-val analysis first')
        part3c_test(solver)
    elif args.stage == 'part3d-val':
        if not SELECTION3C.exists():
            p.error(f'no selection yet ({SELECTION3C.name}); run the part3c-val analysis first')
        part3d_val(solver)
    elif args.stage == 'part3d-test':
        if not SELECTION3D.exists():
            p.error(f'no selection yet ({SELECTION3D.name}); run the part3d-val analysis first')
        part3d_test(solver)
    else:
        path, before = (SELECTION3, 'part3-grid') if args.stage == 'part3-test' else (SELECTION3B, 'part3b-val')
        if not path.exists():
            p.error(f'no selection yet ({path.name}); run the {before} analysis first')
        part3_test(solver, args.stage)


if __name__ == '__main__':
    main()
