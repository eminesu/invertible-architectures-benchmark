"""FR3 Task 2 (sampling and post-training optimisation) on Eminesu's Task 1 models.
Report and decision rules: docs/reports/2026-12-06_fr3-task2-sampling.md (rules fixed before any run).

    .venv/Scripts/python.exe experiments/run_fr3_task2.py part1-val             # prints the plan only
    .venv/Scripts/python.exe experiments/run_fr3_task2.py part1-val --execute   # runs it

Stages, in this order; run experiments/analyze_fr3_task2.py after each one:
  part1-val   Euler x 64 and midpoint x 32 (both 64 NFE), validation, the four seed-0 checkpoints
  part1-test  the same on test, all eight checkpoints (Euler x 64 is re-run on this machine, so the times
              compare and both solvers start from the same x(0))
  part2-val   at the Part 1 solver, validation, seed-0 checkpoints: latent scale 0.75 / 0.5 / 0.25 and
              truncation at |x(0)| = 4.5; calibration (validation) of these four and of scale 1.0
  part2-tail  tail stress test (x(0) with |x(0)| > 4.5, 500k draws) of the FMPE seed-0 checkpoints
  part2-test  the settings chosen on validation (metrics/analysis/fr3_task2_part2_selection.json, written
              by the analysis) on test, all eight checkpoints; calibration (test) of these and of scale 1.0
  part3-grid  fine-tuning grid on the FMPE seed-0 checkpoints, each task: 1 / 5 / 20 epochs x start lr 1e-5 /
              1e-4 (experiments/finetune_fmpe.py), each scored on validation at the Part 1 solver
  part3-test  the setting chosen per task (metrics/analysis/fr3_task2_part3_selection.json) applied to all
              four checkpoints of that task, each scored on test; "before" is the Part 1 test result
  part3b-val  (post hoc, after Part 3) fine-tuning on new data (finetune_fmpe.py --fresh-data), FMPE seed-0
              checkpoints, each task: 20 epochs x start lr 1e-4 / 1e-5, each scored on validation
  part3b-test the setting that passes on validation (metrics/analysis/fr3_task2_part3b_selection.json) on
              all four checkpoints of its task, scored on test; tasks without a passing setting are skipped
  part3c-val  (post hoc, after Part 3b) refinement of the samples (experiments/refine_fr3_task2.py): raw, clamp
              to the joint limits, and DLS with 1/2/3/5/10 steps x damping 1e-3/1e-2/1e-1; FMPE seed-0
              checkpoints, each task, validation
  part3c-test the DLS setting chosen per task (metrics/analysis/fr3_task2_part3c_selection.json) and clamp on
              test, all eight checkpoints of the task: the four Task 1 ones and their Part 3b fine-tunes
  part3d-val  (post hoc, after the Part 3c test) FMPE seed-0 checkpoints, validation, against the Part 3c DLS:
              (a) midpoint x 32 + the same DLS; (b) a diagnosis of the samples that still miss 1 mm / 1 deg
              (experiments/diagnose_refine_fr3_task2.py); (c) the limit-aware LM after 10 and 30 iterations
              and, as a control, DLS with 30 steps. Never rewrites a Part 3c result (--keep-existing)
  part3d-test the refinement chosen on validation (metrics/analysis/fr3_task2_part3d_selection.json) on test,
              the 16 models of part3c-test, from their Part 3c raw samples (checked, not rewritten)

Checkpoints: FMPE alpha = 1 3M (300 epochs), seeds 0-2, and cFMPE 3M (300 epochs), seed 0, on fr3_6d and
fr3_5d. Evaluation seed 0, --redraw-nonfinite, cFMPE at its nominal prior with --chunk 8192 (as Task 1).
Every name carries _t2, so no Task 1 result is overwritten. Finished outputs are skipped, so a stage can be
restarted. The four ground-truth files must have the verified sha256 before a run
(bash scripts/install_fr3_ground_truth.sh); every new result's gt_sha256 is checked after its run.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evaluate_fmpe import latent_tag
from experiments.finetune_fmpe import finetune_name

# The verified ground truth (docs/reports/2026-12-02_fr3-shared-ground-truth-convergence-seeds.md, Part A);
# the same values as experiments/run_fr3_partb_stage2.py, which needs pandas and is not imported here.
GT_VAL = {'fr3_6d': '28a1c3cb09ac0a98cae41165ac7a991bba47eb861bd69ce3c205756b9dcefe3b',
          'fr3_5d': '90a6fa733143b6a1d8da5679857a327beca5bf08ccf8d80f7751bd0fc384182a'}
GT_TEST = {'fr3_6d': '711109df632d22444df9f80fbe87ac994d71687e44c6b6796eddaa4777c01063',
           'fr3_5d': 'bf60146d296ef6541c2f33224b26f9c6bcebe5604c4e62ef4b207fa99b80ecc8'}
CFMPE_TAG = 'width1-1-1-1-1-1-1'

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'metrics' / 'results'
OUT = ROOT / 'metrics' / 'analysis'
PY = sys.executable
TAG = 't2'
TASKS = ('fr3_6d', 'fr3_5d')
FAMILIES = ('fmpe', 'cfmpe')
SOLVERS = ('euler:64', 'midpoint:32')
LATENTS = {  # name: (latent_scale, truncate_radius); scale1.0 is the plain model (the Part 1 result)
    'scale1.0': (1.0, None),
    'scale0.75': (0.75, None),
    'scale0.5': (0.5, None),
    'scale0.25': (0.25, None),
    'trunc4.5': (1.0, 4.5),
}
TAIL_RADIUS, TAIL_N = 4.5, 500_000
FT_EPOCHS = (1, 5, 20)
FT_LRS = (1e-5, 1e-4)
RUNS = ROOT / 'experiments' / 'runs'
DECISION = OUT / 'fr3_task2_part1_decision.json'
SELECTION = OUT / 'fr3_task2_part2_selection.json'
SELECTION3 = OUT / 'fr3_task2_part3_selection.json'
FRESH_SETTINGS = ((20, 1e-4), (20, 1e-5))  # Part 3b: (epochs, start lr), each on new data every epoch
SELECTION3B = OUT / 'fr3_task2_part3b_selection.json'
DLS_STEPS = (1, 2, 3, 5, 10)              # Part 3c grid
DLS_DAMPINGS = (1e-3, 1e-2, 1e-1)
SELECTION3C = OUT / 'fr3_task2_part3c_selection.json'
MIDPOINT = 'midpoint:32'                   # Part 3d (a)
DLS_MORE = 30                              # Part 3d: DLS control with more steps, and "needs more steps"
LM_STEPS = (10, 30)                        # Part 3d (c): LM iterations scored
LM_DAMPING = 0.1                           # LM starting damping
SELECTION3D = OUT / 'fr3_task2_part3d_selection.json'


def checkpoints(family, task):
    if family == 'fmpe':
        return [f'{task}_fmpe_e300_s0', f'{task}_fmpe_e300_s1_d0', f'{task}_fmpe_e300_s2_d0']
    return [f'{task}_cfmpe_e300_s0']


def family_of(run):
    return 'cfmpe' if '_cfmpe_' in run else 'fmpe'


def task_of(run):
    return run[:len('fr3_6d')]


ALL = [r for t in TASKS for f in FAMILIES for r in checkpoints(f, t)]
SEED0 = [r for r in ALL if r.endswith('_s0')]


def latent_flags(setting):
    scale, radius = LATENTS[setting]
    return (['--latent-scale', scale] if scale != 1.0 else []) + \
           (['--truncate-radius', radius] if radius is not None else [])


def suffix(solver, setting, split):
    method, steps = solver.split(':')
    return f'_{method}x{steps}' + latent_tag(*LATENTS[setting]) + ('_val' if split == 'val' else '')


def result_stem(run, solver, setting, split):
    """metrics/results/<stem>.{json,npz} of an evaluate_fmpe / evaluate_conditional_fmpe run."""
    width = f'_{CFMPE_TAG}' if family_of(run) == 'cfmpe' else ''
    return f'{task_of(run)}_{run}_{TAG}{width}' + suffix(solver, setting, split)


def refine_tag(steps=None, damping=None, raw=False):
    """Part 3c variant suffix, as experiments/refine_fr3_task2.py names it."""
    if raw:
        return '_raw'
    return '_clamp' if steps is None else f'_dls{int(steps)}_lam{damping:g}'


def lm_tag(steps, damping):
    """Part 3d LM variant suffix, as experiments/refine_fr3_task2.py names it."""
    return f'_lm{int(steps)}_lam{damping:g}'


def diagnosis_path(task):
    return OUT / f'fr3_task2_part3d_diagnosis_{task}.json'


def choice_variant(choice, damping):
    """(refine_fr3_task2 arguments, variant suffix) of a Part 3d refinement choice ('LM 30' or 'DLS 30')."""
    if choice == f'LM {max(LM_STEPS)}':
        return ['--lm-steps', max(LM_STEPS), '--lm-damping', f'{LM_DAMPING:g}'], lm_tag(max(LM_STEPS), LM_DAMPING)
    if choice == f'DLS {DLS_MORE}':
        return ['--steps', DLS_MORE, '--damping', f'{damping:g}'], refine_tag(DLS_MORE, damping)
    raise ValueError(choice)


def refine_stem(run, solver, variant, split):
    """metrics/results/<stem>.{json,npz} of one Part 3c variant (variant: a refine_tag)."""
    return result_stem(run, solver, 'scale1.0', 'test') + variant + ('_val' if split == 'val' else '')


def refine_variants(steps, dampings):
    return [refine_tag(raw=True), refine_tag()] + [refine_tag(k, lam) for lam in dampings for k in steps]


def fresh_runs(task, selection3b=None):
    """The Part 3b fine-tunes of a task's four checkpoints (empty if the task stopped at validation)."""
    path = Path(selection3b or SELECTION3B)
    if not path.exists():
        raise SystemExit(f'no Part 3b selection ({path.name}); Part 3c needs the Part 3b runs')
    sel = json.loads(path.read_text(encoding='utf-8'))['tasks'][task]
    if not sel['passes']:
        return []
    return [finetune_name(run, sel['epochs'], sel['lr'], fresh=True) for f in FAMILIES for run in checkpoints(f, task)]


def calibration_name(run, solver, setting, split):
    return f'{run}_{TAG}' + suffix(solver, setting, split)


def calibration_stem(run, solver, setting, split):
    return f'{task_of(run)}_{calibration_name(run, solver, setting, split)}_calibration'


def tail_stem(run, solver):
    method, steps = solver.split(':')
    return f'{task_of(run)}_fmpe_tail_divergence_r{TAIL_RADIUS:g}_{TAG}_{method}x{steps}'


def evaluate_cmd(run, split, solvers, setting='scale1.0'):
    common = ['--split', split, '--device', 'cuda', '--seed', 0, '--solver', *solvers, '--redraw-nonfinite',
              '--name', f'{run}_{TAG}', *latent_flags(setting)]
    if family_of(run) == 'fmpe':
        return [PY, '-u', 'experiments/evaluate_fmpe.py', run, *common]
    return [PY, '-u', 'experiments/evaluate_conditional_fmpe.py', run, *common, '--threads', 4, '--chunk', 8192]


def calibration_cmd(run, solver, setting, split):
    """FMPE: experiments/evaluate_calibration.py; cFMPE: the FR3 adapter (evaluate_calibration.py has no FR3
    prior for cFMPE), at its nominal prior with --chunk 8192 as in the cFMPE evaluations. Both call
    metrics.calibration.calibration with 1000 draws per pose."""
    common = ['--solver', solver, '--device', 'cuda', '--seed', 0, '--split', split,
              '--name', calibration_name(run, solver, setting, split), *latent_flags(setting)]
    if family_of(run) == 'fmpe':
        return [PY, '-u', 'experiments/evaluate_calibration.py', 'auto', run, *common]
    return [PY, '-u', 'experiments/evaluate_fr3_fif_cfmpe_calibration.py', 'cfmpe', run, *common,
            '--chunk', 8192, '--threads', 4]


def refine_cmd(run, split, solver, steps, dampings):
    return [PY, '-u', 'experiments/refine_fr3_task2.py', run, '--split', split, '--solver', solver,
            '--steps', *steps, '--damping', *[f'{lam:g}' for lam in dampings], '--device', 'cuda', '--seed', 0,
            '--reference', result_stem(run, solver, 'scale1.0', split)]


def finetune_cmd(run, epochs, lr, fresh=False):
    return ([PY, '-u', 'experiments/finetune_fmpe.py', run, '--epochs', epochs, '--lr', f'{lr:g}', '--device', 'cuda']
            + (['--fresh-data'] if fresh else []))


def tail_cmd(run, solver):
    method, steps = solver.split(':')
    return [PY, '-u', 'experiments/fmpe_tail_divergence.py', run, '--n', TAIL_N, '--radius', TAIL_RADIUS,
            '--solver', solver, '--device', 'cuda', '--seed', 0, '--tag', f'{TAG}_{method}x{steps}']


def jobs(stage, solver=None, selection=None):
    """(command, [(output json path, expected gt_sha256 or None)]) for every job of a stage, finished or not."""
    out = []
    if stage in ('part1-val', 'part1-test'):
        split = 'val' if stage == 'part1-val' else 'test'
        for run in (SEED0 if split == 'val' else ALL):
            gt = (GT_VAL if split == 'val' else GT_TEST)[task_of(run)]
            for s in SOLVERS:  # one job per solver, so a finished one is never redone
                out.append((evaluate_cmd(run, split, [s]), [(RES / f'{result_stem(run, s, "scale1.0", split)}.json', gt)]))
    elif stage == 'part2-val':
        for run in SEED0:
            gt = GT_VAL[task_of(run)]
            for setting in LATENTS:
                if setting != 'scale1.0':
                    out.append((evaluate_cmd(run, 'val', [solver], setting),
                                [(RES / f'{result_stem(run, solver, setting, "val")}.json', gt)]))
            for setting in LATENTS:
                out.append((calibration_cmd(run, solver, setting, 'val'),
                            [(RES / f'{calibration_stem(run, solver, setting, "val")}.json', gt)]))
    elif stage == 'part2-tail':
        for run in SEED0:
            if family_of(run) == 'fmpe':
                out.append((tail_cmd(run, solver), [(RES / f'{tail_stem(run, solver)}.json', None)]))
    elif stage == 'part2-test':
        for key, sel in selection['groups'].items():
            family, task = key.split('|')
            for run in checkpoints(family, task):
                gt = GT_TEST[task]
                for setting in sel['test_settings']:
                    out.append((evaluate_cmd(run, 'test', [solver], setting),
                                [(RES / f'{result_stem(run, solver, setting, "test")}.json', gt)]))
                for setting in ['scale1.0', *sel['test_settings']]:
                    out.append((calibration_cmd(run, solver, setting, 'test'),
                                [(RES / f'{calibration_stem(run, solver, setting, "test")}.json', gt)]))
    elif stage == 'part3-grid':
        for task in TASKS:
            run = checkpoints('fmpe', task)[0]
            for epochs in FT_EPOCHS:
                for lr in FT_LRS:
                    ft = finetune_name(run, epochs, lr)
                    out.append((finetune_cmd(run, epochs, lr), [(RUNS / ft / 'model.pt', None)]))
                    out.append((evaluate_cmd(ft, 'val', [solver]),
                                [(RES / f'{result_stem(ft, solver, "scale1.0", "val")}.json', GT_VAL[task])]))
    elif stage == 'part3b-val':
        for task in TASKS:
            run = checkpoints('fmpe', task)[0]
            for epochs, lr in FRESH_SETTINGS:
                ft = finetune_name(run, epochs, lr, fresh=True)
                out.append((finetune_cmd(run, epochs, lr, fresh=True), [(RUNS / ft / 'model.pt', None)]))
                out.append((evaluate_cmd(ft, 'val', [solver]),
                            [(RES / f'{result_stem(ft, solver, "scale1.0", "val")}.json', GT_VAL[task])]))
    elif stage in ('part3-test', 'part3b-test'):
        fresh = stage == 'part3b-test'
        for task in TASKS:
            sel = selection['tasks'][task]
            if fresh and not sel['passes']:
                continue  # Part 3b: a task without a passing setting stops at validation
            epochs, lr = sel['epochs'], sel['lr']
            for family in FAMILIES:
                for run in checkpoints(family, task):
                    ft = finetune_name(run, epochs, lr, fresh=fresh)
                    out.append((finetune_cmd(run, epochs, lr, fresh=fresh), [(RUNS / ft / 'model.pt', None)]))
                    out.append((evaluate_cmd(ft, 'test', [solver]),
                                [(RES / f'{result_stem(ft, solver, "scale1.0", "test")}.json', GT_TEST[task])]))
    elif stage == 'part3c-val':
        for task in TASKS:
            run = checkpoints('fmpe', task)[0]
            out.append((refine_cmd(run, 'val', solver, DLS_STEPS, DLS_DAMPINGS),
                        [(RES / f'{refine_stem(run, solver, v, "val")}.json', GT_VAL[task])
                         for v in refine_variants(DLS_STEPS, DLS_DAMPINGS)]))
    elif stage == 'part3c-test':
        for task in TASKS:
            sel = selection['tasks'][task]
            steps, damping = (sel['steps'],), (sel['damping'],)
            for run in [r for f in FAMILIES for r in checkpoints(f, task)] + fresh_runs(task):
                out.append((refine_cmd(run, 'test', solver, steps, damping),
                            [(RES / f'{refine_stem(run, solver, v, "test")}.json', GT_TEST[task])
                             for v in refine_variants(steps, damping)]))
    elif stage == 'part3d-val':
        for task in TASKS:
            run, gt = checkpoints('fmpe', task)[0], GT_VAL[task]
            sel = selection['tasks'][task]
            steps, damping = sel['steps'], sel['damping']
            # (a) midpoint x 32 samples (Part 1 validation draws), the Part 3c DLS
            out.append((refine_cmd(run, 'val', MIDPOINT, (steps,), (damping,)) + ['--keep-existing'],
                        [(RES / f'{refine_stem(run, MIDPOINT, v, "val")}.json', gt)
                         for v in refine_variants((steps,), (damping,))]))
            # (c) LM and the DLS control on the Part 1 / Part 3c samples
            out.append((refine_cmd(run, 'val', solver, (DLS_MORE,), (damping,))
                        + ['--lm-steps', *LM_STEPS, '--lm-damping', f'{LM_DAMPING:g}', '--keep-existing'],
                        [(RES / f'{refine_stem(run, solver, v, "val")}.json', gt)
                         for v in (refine_tag(DLS_MORE, damping), *(lm_tag(k, LM_DAMPING) for k in LM_STEPS))]))
            # (b) diagnosis
            out.append(([PY, '-u', 'experiments/diagnose_refine_fr3_task2.py', run, '--split', 'val', '--solver',
                         solver, '--steps', steps, '--more', DLS_MORE, '--damping', f'{damping:g}', '--lm-steps',
                         max(LM_STEPS), '--device', 'cuda', '--seed', 0, '--out', diagnosis_path(task)],
                        [(diagnosis_path(task), None)]))
    elif stage == 'part3d-test':
        for task in TASKS:
            sel = selection['tasks'][task]
            if sel['refinement_choice'] is None:
                continue  # nothing passed on validation: the Part 3c DLS stays
            args, v = choice_variant(sel['refinement_choice'], sel['reference']['damping'])
            for run in [r for f in FAMILIES for r in checkpoints(f, task)] + fresh_runs(task):
                out.append(([PY, '-u', 'experiments/refine_fr3_task2.py', run, '--split', 'test', '--solver', solver,
                             *args, '--device', 'cuda', '--seed', 0,
                             '--reference', result_stem(run, solver, 'scale1.0', 'test'), '--keep-existing'],
                            [(RES / f'{refine_stem(run, solver, v, "test")}.json', GT_TEST[task])]))
    else:
        raise ValueError(stage)
    return out


def gpu_free(wait_minutes=30):
    """True once nvidia-smi lists no other Python compute process (polls every 30 s). Unlike
    run_fr3_partb_stage2.gpu_free, other programs (e.g. a launcher holding a GPU context on Windows) do
    not count as busy."""
    for _ in range(wait_minutes * 2 + 1):
        try:
            out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,name', '--format=csv,noheader'],
                                 capture_output=True, text=True).stdout
        except FileNotFoundError:
            print('[warning] nvidia-smi not found; cannot check that the GPU is free', flush=True)
            return True
        busy = [line.strip() for line in out.splitlines() if 'python' in line.lower()]
        if not busy:
            return True
        print(f'[gpu busy] {busy}', flush=True)
        time.sleep(30)
    return False


def check_ground_truth():
    """The four verified ground-truth files must be the ones the evaluator will read."""
    from metrics.benchmarks import load_test_conditions
    from metrics.evaluate import gt_sha256
    bad = []
    for task in TASKS:
        for split, ref in (('val', GT_VAL), ('test', GT_TEST)):
            got = gt_sha256(task, load_test_conditions(task, split)[0])
            if got != ref[task]:
                bad.append(f'{task} {split}: {got} (expected {ref[task]})')
    if bad:
        raise SystemExit('Ground truth is not the verified one; run bash scripts/install_fr3_ground_truth.sh\n  '
                         + '\n  '.join(bad))


def check_outputs(outputs):
    for path, gt in outputs:
        if not path.exists():
            raise SystemExit(f'expected output is missing: {path}')
        if gt is not None and json.loads(path.read_text(encoding='utf-8')).get('gt_sha256') != gt:
            raise SystemExit(f'{path.name}: gt_sha256 is not the verified {gt[:8]}...; result not usable')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['part1-val', 'part1-test', 'part2-val', 'part2-tail', 'part2-test',
                                     'part3-grid', 'part3-test', 'part3b-val', 'part3b-test', 'part3c-val',
                                     'part3c-test', 'part3d-val', 'part3d-test'])
    p.add_argument('--solver', default=None,
                   help=f'Parts 2 and 3; default: the Part 1 decision ({DECISION.relative_to(ROOT)})')
    p.add_argument('--execute', action='store_true', help='run the jobs (default: print the plan only)')
    args = p.parse_args(argv)

    solver, selection = None, None
    if args.stage.startswith(('part2', 'part3')):
        if args.solver is None:
            if not DECISION.exists():
                p.error(f'no Part 1 decision yet ({DECISION.relative_to(ROOT)}); run the Part 1 analysis or pass --solver')
            args.solver = json.loads(DECISION.read_text(encoding='utf-8'))['solver']
        if args.solver not in SOLVERS:
            p.error(f'--solver must be one of {SOLVERS}')
        solver = args.solver
    if args.stage in ('part2-test', 'part3-test', 'part3b-test', 'part3c-test', 'part3d-val', 'part3d-test'):
        path, before = {'part2-test': (SELECTION, 'part2-val'), 'part3-test': (SELECTION3, 'part3-grid'),
                        'part3b-test': (SELECTION3B, 'part3b-val'),
                        'part3c-test': (SELECTION3C, 'part3c-val'),
                        'part3d-val': (SELECTION3C, 'part3c-val'),
                        'part3d-test': (SELECTION3D, 'part3d-val')}[args.stage]
        if not path.exists():
            p.error(f'no selection yet ({path.relative_to(ROOT)}); run the {before} analysis first')
        selection = json.loads(path.read_text(encoding='utf-8'))
        if selection['solver'] != solver:
            p.error(f"the selection was made at {selection['solver']}, not {solver}")

    todo = [(cmd, outs) for cmd, outs in jobs(args.stage, solver, selection)
            if not all(path.exists() for path, _ in outs)]
    total = len(jobs(args.stage, solver, selection))
    print(f'{args.stage}: {len(todo)} of {total} jobs to run' + (f' (solver {solver})' if solver else ''))
    for cmd, _ in todo:
        print('  ' + ' '.join(map(str, cmd[1:])))
    if not args.execute:
        print('Plan only; add --execute to run.')
        return [[str(c) for c in cmd] for cmd, _ in todo]

    check_ground_truth()
    for i, (cmd, outs) in enumerate(todo, 1):
        if not gpu_free():
            raise SystemExit('the GPU is busy; stopped so the timings stay comparable')
        print(f'[{i}/{len(todo)}]', ' '.join(map(str, cmd[1:])), time.strftime('%H:%M:%S'), flush=True)
        subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)
        check_outputs(outs)
    print(f'{args.stage}: done. Next: .venv/Scripts/python.exe experiments/analyze_fr3_task2.py {args.stage}')
    return [[str(c) for c in cmd] for cmd, _ in todo]


if __name__ == '__main__':
    main()
