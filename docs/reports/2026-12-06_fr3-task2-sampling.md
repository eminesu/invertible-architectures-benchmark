# FR3 Task 2: sampling and post-training optimisation

**Status: draft. Parts 1–3 and Part 3b (post hoc) run (2026-12-07).** The decision rules below were written on 2026-12-06,
before any Task 2 run, and are not changed after seeing results. A summary is at the end.

## Scope

Models: Eminesu's Task 1 checkpoints (`docs/reports/2026-12-02_fr3-shared-ground-truth-convergence-seeds.md`),
both tasks (`fr3_6d`, `fr3_5d`):

| model | checkpoints | seeds |
|---|---|---|
| FMPE α = 1 3M, 300 epochs | `fr3_<task>_fmpe_e300_s0`, `_s1_d0`, `_s2_d0` | 0, 1, 2 (same training data) |
| cFMPE 3M, 300 epochs, at its nominal prior | `fr3_<task>_cfmpe_e300_s0` | 0 |

Deviations from the task description, decided before the runs:

- **IKFlow is not evaluated.** The task asks to refine "at least FMPE and IKFlow". Task 2 covers only the
  FMPE and cFMPE checkpoints of Task 1.
- **Refinement means fine-tuning the model, not numerical IK.** Part 3 continues training each checkpoint
  for a few epochs with its own loss. It does not apply damped least squares to the samples. This departs
  from the written criterion ("a few steps of numerical IK") and from "without retraining".
- **cFMPE has one seed.** Its rows have no seed standard deviation. Every Task 2 comparison is within one
  checkpoint and paired, so one seed is enough for the comparison itself.
- **FMPE α = 0 and the 1M and 10M models are not included.**

Hardware: every Task 2 run is on one laptop, NVIDIA GeForce GTX 1650 Ti (4 GB), PyTorch 2.14.1+cu126,
Windows 11, one GPU job at a time. Task 1 ran on an RTX 3060 Laptop. Inference times are therefore compared
only within Task 2. Euler × 64 is re-run here and not taken from Task 1. Sampling 10⁶ FMPE 3M samples takes
about 290 s here, against about 102 s in Task 1.

Ground truth: the four verified files of Task 1 (val `28a1c3cb…` / `90a6fa73…`, test `711109df…` /
`bf60146d…` for `fr3_6d` / `fr3_5d`). Before Task 2, this machine's `metrics/cache/` held four older,
locally generated FR3 ground-truth files with other hashes (2026-11-12). They were moved to
`metrics/cache/local_fr3_gt_2026-11-12_backup/` and the verified files were installed with
`scripts/install_fr3_ground_truth.sh`. FR3 results scored on this machine between 2026-11-12 and
2026-12-06 may have used the unverified files. Every Task 2 result records its `gt_sha256`, and the
driver stops if it is not the verified one.

## Protocol and decision rules (fixed before the runs)

Common to every part:

- Evaluation seed 0, `--redraw-nonfinite`. cFMPE runs use `--chunk 8192`, as in Task 1.
- Validation (200 poses) is used for choices. Test (1000 poses) is used for the reported numbers.
- **Paired difference.** Two results of one checkpoint score the same poses, and with the same seed they
  start from the same x(0) draws. For each pose, d = metric(B) − metric(A). The report gives the mean of d
  and its standard error s/√n. A difference *counts* when |mean| > 2 standard errors.
- **Criterion tie rule.** The criterion's rule is reported next to the paired difference: a difference of
  the mean Err_post below 5 × 10⁻⁴ is a tie. Task 1 found this rule coarse for 1000-pose means, whose
  standard error is about 3 × 10⁻⁵.

### Part 1: midpoint × 32 vs Euler × 64

Both use 64 network evaluations per sample. The comparison was first made on validation only, on the
50-epoch seed-0 checkpoints. FMPE is in `2026-11-11_fr3-fmpe.md` and `2026-11-12_fr3-fmpe-followup.md`;
cFMPE is in `2026-11-11_fr3-fif-cfmpe-implementation.md`. There, midpoint had the slightly lower Err_post,
below 5 × 10⁻⁴, and Euler the clearly better pose metrics, so Euler × 64 was kept. Task 2 repeats the
comparison on the Task 1 checkpoints and adds test. All eight checkpoints are run on test, and the seed-0
checkpoints on validation. The table reports Err_post, Err_resim, position and rotation error (axis error
on `fr3_5d`) as median and p95, success at 1 mm / 1° and 10 mm / 5°, joint-limit violation, coverage and
time per 10⁶ samples.

**Rule.** Midpoint × 32 replaces Euler × 64 only if it passes on all six FMPE test checkpoints (three
seeds × two tasks). On each, it must lower Err_post by more than 2 standard errors (paired). Its median
position error also must not rise by more than 2 standard errors. Otherwise Euler × 64, the current
standard, stays. cFMPE is reported but does not enter the rule. Parts 2 and 3 use the chosen solver.

### Part 2: Gaussian tails

Settings of the base Gaussian x(0) ~ N(0, I₇):

- scale 1.0, the reference;
- scale 0.75, 0.5 and 0.25, which multiply x(0);
- truncation at |x(0)| = 4.5. Draws outside the ball are redrawn. This is the radius where Task 1's
  stress test found the diverging samples.

On validation, every setting runs on the seed-0 checkpoints. Each gets the Part 1 metrics, calibration
(`metrics.calibration`, 1000 draws per pose: marginal and joint coverage error, spread against the ground
truth) and diverged samples. Two counts of diverged samples are reported: non-finite samples (redrawn) and
finite samples with any joint beyond 10 rad. Diverging samples are rare (about 1 in 10⁶), so the tail
stress test of Task 1 (500k draws with |x(0)| > 4.5) is re-run on the FMPE seed-0 checkpoints. The
probability of starting in that region is reported for each setting.

**Rule.** A setting is chosen separately for each model and task, on that model's seed-0 validation
result. It is chosen only if its Err_post is lower than at scale 1.0 by more than 2 standard errors. If
several are, the one with the lowest Err_post wins. Otherwise scale 1.0 stays. The setting with the
highest success at 1 mm / 1° is also run on test as a separate row, if it differs. On test, every
checkpoint of that model and task runs the chosen setting(s), with calibration for each, and calibration
of scale 1.0 as the reference. Calibration and coverage are reported next to every accuracy change.

### Part 3: fine-tuning

- **Start and data.** Each checkpoint's weights are trained further with its own flow-matching loss, on
  its own training data. The data is rebuilt from its data seed. Its sha256 is checked against the run's
  `config.json`, or, for the seed-0 runs, whose configs have none, against the Task 1 Part C table
  (`metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_data.csv`). The normalisation is
  checked against the checkpoint's.
- **Optimizer.** Plain Adam, weight decay 10⁻⁵, gradient clip 10 and batch 1000, as in the original
  training. The checkpoints hold no optimizer state and their learning rate ended at 0. So Adam's moment
  estimates are first filled by 1 epoch at learning rate 0. The script checks that this epoch leaves the
  weights unchanged. The learning rate then follows a cosine from its start value to 0. No EMA.
- **Check.** The validation loss (the training script's fixed noise) is logged before fine-tuning. It
  should equal the run's last logged value; the script warns if they differ by more than 10⁻³.
- **Grid.** FMPE seed 0, each task: 1, 5 or 20 epochs × start learning rate 10⁻⁵ or 10⁻⁴. Each is scored
  on validation at the Part 1 solver.
- **Rule.** For each task, the grid setting with the lowest validation Err_post wins (ties: fewer epochs,
  then the lower learning rate). Its paired difference to the checkpoint is reported. The setting is applied
  to all four checkpoints of that task (three FMPE seeds and cFMPE), and each is scored on test against its
  own Part 1 test result. Test is run even if no setting beats the checkpoint on validation. Fine-tuned
  models get new run names, `<run>_ft<E>e_lr<lr>`; the Task 1 checkpoints are not changed.
- **Time.** Sampling time per sample does not change, so the "extra time" is the one-off training time
  (the lr-0 epoch included).

The first version of this rule (written before the code) said "the same setting is applied to all eight
checkpoints". It was made precise when the code was written, before any Part 3 run: the grid is run per
task, so the setting is chosen per task.

### Part 3b: fine-tuning on new data (added on 2026-12-07, after the Part 3 results)

This part was decided after Part 3 had been run and analysed, so it is a post-hoc exploration. It is
reported separately and does not change the Part 3 result. Its rule was written here before any Part 3b
run.

- **Why.** Part 3 continued training on the 10⁶ samples each checkpoint had already seen 300 times, and
  found no gain. The checkpoints' final training loss is below their validation loss (FMPE seed 0: by 0.058
  on `fr3_6d`, 0.029 on `fr3_5d`). On `fr3_6d` that gap was near 0 at epoch 50. So the models may be partly
  memorising their training data. Part 3b tests whether training on samples they have not seen helps.
- **Method.** As Part 3, except the data of the fine-tuning epochs:
  - unchanged: the lr-0 fill epoch on the run's own data, Adam, the cosine to 0, the loss, batch, weight
    decay and clip, the validation loss on the run's own 20k validation pairs, and the model's
    normalisation;
  - changed: each fine-tuning epoch uses a new training set of 10⁶ samples from the same prior and forward
    model. Epoch e (from 0) uses data seed 100 + e, which is generator seed 10 100 + e, as in the training
    scripts. These seeds differ from every training data seed in the repository (0–2) and from the
    benchmark pose seeds (20210126 test, 20210127 validation).
- **Settings.** FMPE seed 0, each task: 20 epochs × start lr 10⁻⁴ and 10⁻⁵, each scored on validation at
  the Part 1 solver. The grid's 20-epoch runs on the run's own data are the control: same schedule, same
  seed, and the data is the only difference.
- **Rule.** For each task, a setting passes if, on validation, its Err_post is lower than the checkpoint's
  by more than 2 standard errors (paired), and its median position error is not higher by more than 2
  standard errors. If both pass, the lower Err_post wins (ties: the lower lr). A task with a passing
  setting runs it on test on all four checkpoints, fine-tuned on the same new data, against their Part 1
  test results. A task without one stops at validation.
- **Time.** About 26 s per epoch: 20 s of training and about 6 s to draw the data. One fine-tune takes
  about 9 minutes.

### Part 3c: refinement of the samples (added on 2026-12-07, after Part 3b)

This part is post hoc too. It was decided after the Part 3 and 3b results, following a literature search:
learned IK samplers such as IKFlow and CppFlow polish their samples with a few Levenberg–Marquardt steps.
It is the criterion's original wording ("a few steps of numerical IK"), which Part 3 had replaced by
fine-tuning. The models are not changed. The rule was written here before any Part 3c run.

- **Models.** The 8 Task 1 checkpoints and their 8 Part 3b fine-tunes (20 epochs, start lr 10⁻⁴, new data).
- **Samples.** Drawn once per model, as in Part 1 and Part 3b: Euler × 64, evaluation seed 0, the same
  warm-up calls and redraws of non-finite samples. So the unrefined samples are those of the Part 1 and
  Part 3b results; the script records how far its raw scores are from them. Every variant below is scored
  on the same samples, so every difference is paired per pose.
- **Variants.**
  - raw: the samples as drawn;
  - clamp: every joint clamped into its URDF limits;
  - DLS-k: k damped least squares steps, dq = J_wᵀ (J_w J_wᵀ + λ² I)⁻¹ e_w, from the clamped samples,
    clamping after every step.

  On `fr3_6d` DLS moves all 7 joints. The error is [position; rotation vector of R* Rᵀ], with the
  geometric Jacobian at the flange. On `fr3_5d` it moves joints 1–6 only (`pa_jacobian`). The error is
  [position; axis error in the tangent chart at the target axis]. Joint 7, the free roll, is only clamped,
  which does not move the pose. The position rows are weighted so that 1 mm counts as much as 1°, the two
  parts of the success threshold; λ is in the same units. Computed in float64 on the GPU.
- **Grid.** FMPE seed 0, each task, validation: k ∈ {1, 2, 3, 5, 10} × λ ∈ {10⁻³, 10⁻², 10⁻¹}.
- **Rule.** For each task, the DLS setting with the highest validation success at 1 mm / 1° is the
  reference. Every setting whose success is lower than the reference's by at most 2 standard errors (paired
  per pose) ties with it. Of the tied settings, the fewest steps win, then the smaller λ. The chosen
  setting, and clamp, run on test on all 8 checkpoints of the task (4 from Task 1, 4 from Part 3b). Both are
  reported against raw: Err_post, Err_resim, pose errors, success at both thresholds, joint-limit
  violation, coverage and time. No rule decides whether clamp or DLS is adopted.
- **Time.** The refinement's compute time is added to the sampling time, per 10⁶ samples.

### Part 3d: beyond the chosen refinement (added on 2026-12-08, after the Part 3c test)

Post hoc as well, decided after the Part 3c test results. This part runs on validation only (FMPE seed 0,
each task). A variant that passes goes to test (the 16 models of Part 3c) only after a separate go. The
reference is the Part 3c choice: Euler × 64 samples, DLS with 10 steps at λ = 10⁻¹, whose validation
results Part 3c already wrote. The rules were written here before any Part 3d run.

- **(a) Midpoint × 32 + DLS.** Part 1 found midpoint × 32 better on Err_post but worse on pose, and DLS
  removes most of the pose error. The midpoint × 32 samples of the Part 1 validation run are drawn again
  (the script checks they are the same) and refined with the same DLS (10 steps, λ = 10⁻¹). Both solvers
  start from the same x(0) on the same poses, so the comparison with the reference is paired per pose.
  **Rule:** it passes on a task if its Err_post is lower than the reference's by more than 2 standard
  errors and its success at 1 mm / 1° is not lower by more than 2 standard errors. The criterion's
  5 × 10⁻⁴ tie rule is reported as well.
- **(b) Diagnosis of the remaining misses.** Descriptive; it decides nothing. On the Euler × 64 samples,
  every sample that misses 1 mm / 1° after the reference DLS is put in the first class that applies:
  1. *needs more steps*: 20 more steps of the same DLS (30 in all, clamped) bring it within 1 mm / 1°;
  2. *solution beyond a limit*: 30 steps of the same DLS without any clamping, from the raw sample, reach
     1 mm / 1° (the count of those that end outside the limits is reported);
  3. *stuck at a limit*: a refined joint (`fr3_6d`: any of the 7; `fr3_5d`: joints 1–6) is at its limit;
  4. *stuck elsewhere*: none of these.

  Also reported, for missed and for successful samples: the smallest singular value of the weighted
  Jacobian at the refined joints, and whether the raw sample was within 10 mm / 5° and inside the limits.
- **(c) Limit-aware Levenberg–Marquardt (LM).** From the clamped Euler × 64 samples. Each iteration takes
  the DLS step dq = J_wᵀ (J_w J_wᵀ + λ² I)⁻¹ e_w with two changes:
  - a joint at a limit whose step points out of the limits is frozen for that iteration: its Jacobian
    column is set to zero and the step recomputed;
  - λ adapts per sample. A step is accepted only if the weighted error ‖e_w‖ falls; λ is then divided by 3.
    Otherwise the step is rejected and λ is multiplied by 4. λ starts at 10⁻¹ and stays in [10⁻⁴, 10].

  Joints, error, weights, clamping and float64 are those of DLS. LM is scored after 10 and after 30
  iterations; each iteration evaluates one Jacobian, like a DLS step. As a control, DLS with 30 steps
  (λ = 10⁻¹) is scored too, so that a gain from more iterations is not credited to LM.
  **Rule:** a candidate (LM 30, DLS 30) passes on a task if its success at 1 mm / 1° is higher than the
  reference's by more than 2 standard errors (paired per pose) and its Err_post is not higher by more than
  2 standard errors. If both pass, LM 30 is chosen only if its success is higher than DLS 30's by more
  than 2 standard errors; otherwise DLS 30, the simpler one. LM 10 is reported for a comparison at equal
  iterations and decides nothing.
- **Test (go given on 2026-12-08, after the validation results).** The chosen refinement runs on the 16
  models of Part 3c, from the same raw samples. The script checks that they are the same: per-pose median
  position error and success, against the Part 3c raw result, without scoring them again. It is reported
  against the Part 3c DLS and against raw, paired per pose. No further rule; adoption is left open, as in
  Part 3c.

## How to run

Each stage prints its plan unless `--execute` is given. Finished jobs are skipped, so a stage can be
restarted. Each stage is followed by its analysis, which writes `metrics/analysis/fr3_task2_<stage>.{md,csv}`.

```
.venv\Scripts\python.exe experiments\run_fr3_task2.py part1-val --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part1-val
.venv\Scripts\python.exe experiments\run_fr3_task2.py part1-test --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part1-test     # writes fr3_task2_part1_decision.json
.venv\Scripts\python.exe experiments\run_fr3_task2.py part2-val --execute
.venv\Scripts\python.exe experiments\run_fr3_task2.py part2-tail --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part2-val      # writes fr3_task2_part2_selection.json
.venv\Scripts\python.exe experiments\run_fr3_task2.py part2-test --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part2-test
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3-grid --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3-grid     # writes fr3_task2_part3_selection.json
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3-test --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3-test
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3b-val --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3b-val     # writes fr3_task2_part3b_selection.json
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3b-test --execute   # only tasks with a passing setting
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3b-test
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3c-val --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3c-val      # writes fr3_task2_part3c_selection.json
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3c-test --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3c-test
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3d-val --execute
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3d-val      # writes fr3_task2_part3d_selection.json
.venv\Scripts\python.exe experiments\run_fr3_task2.py part3d-test --execute   # the refinement chosen on validation
.venv\Scripts\python.exe experiments\analyze_fr3_task2.py part3d-test
```

All result names carry `_t2`, for example `fr3_6d_fr3_6d_fmpe_e300_s0_t2_midpointx32_ls0.5_val.json`, so
no Task 1 result is overwritten. Fine-tuned runs are written to `experiments/runs/<run>_ft<E>e_lr<lr>/`,
and to `experiments/runs/<run>_ft<E>e_lr<lr>_fresh/` when trained on new data (Part 3b).

## Code changes

- `models/fmpe.py`: `FMPE.sample(..., latent_scale=1.0, truncate_radius=None)`. The defaults draw exactly
  the plain N(0, I) as before; a test checks this. cFMPE inherits both arguments.
- `experiments/evaluate_fmpe.py`, `experiments/evaluate_conditional_fmpe.py`:
  - `--latent-scale` and `--truncate-radius`, which add `_ls<v>` / `_tr<v>` to the result name;
  - redraws use the same latent setting;
  - `n_abs_gt_10rad`, `latent_scale`, `truncate_radius` and `evaluation_seed` are written to the json.
  - `evaluate_fmpe.py` also gets `--conditions` and `--out`, for smoke tests.
- `experiments/evaluate_calibration.py` (FMPE) and `experiments/evaluate_fr3_fif_cfmpe_calibration.py`
  (cFMPE; the shared script has no FR3 prior for cFMPE):
  - `--split val`, `--latent-scale` and `--truncate-radius`;
  - the json records the split, latent setting, solver and `gt_sha256`.
- `metrics/calibration.py`: `calibration(..., split='test')`; the default is unchanged.
- `experiments/fmpe_tail_divergence.py`: `--tag`, so the Task 1 result `*_tail_divergence_r4.5.json` is
  kept.
- New: `experiments/finetune_fmpe.py` (Part 3). It fine-tunes an FMPE or cFMPE run from its `model.pt`
  and writes a new run folder (`config.json`, `log.csv`, `summary.json`, `model.pt`). The original run is
  not touched, and the script refuses to overwrite a finished fine-tuned run. With `--fresh-data`
  (Part 3b), each fine-tuning epoch draws a new training set (data seed 100 + epoch); the script refuses
  seeds that equal the run's own data seed, and records each set's seed and sha256 in `summary.json`.
- New: `experiments/run_fr3_task2.py` (driver), `experiments/analyze_fr3_task2.py` (tables and rules) and
  `tests/test_fr3_task2.py`. Tests for the latent settings are added to `tests/test_fmpe.py`. The Part 3
  tests use a tiny model on the CPU: the lr-0 epoch leaves the weights unchanged, fine-tuning moves only
  weights (not the normalisation), and the learning rate ends at 0.

## Results

### Part 1

All 16 test runs (8 checkpoints × 2 solvers) and the 8 validation runs finished on 2026-12-06, with the
verified ground truth. Full tables: `metrics/analysis/fr3_task2_part1-test.{md,csv}` and
`fr3_task2_part1-val.{md,csv}`.

Test, midpoint × 32 − Euler × 64. The paired columns give the per-pose mean ± standard error; ranges are
over the three FMPE seeds.

| model | task | Δ Err_post (paired) | criterion | Δ median pos. (mm) | Δ median rot./axis (°) | success 1 mm/1°, Euler → midpoint | time ratio |
|---|---|---|---|---|---|---|---|
| FMPE α = 1 3M | fr3_6d | −1.36 to −1.48 × 10⁻⁴ (± 2.2 × 10⁻⁵) | tie | +0.64 to +0.70 | +0.12 to +0.13 | 0.099 → 0.051–0.053 | 0.95–1.00 |
| cFMPE 3M | fr3_6d | −2.48 × 10⁻⁴ ± 2.3 × 10⁻⁵ | tie | +0.58 | +0.12 | 0.079 → 0.047 | 1.00 |
| FMPE α = 1 3M | fr3_5d | −6.4 to −6.9 × 10⁻⁵ (± 5.4 × 10⁻⁶) | tie | +0.45 to +0.54 | +0.07 | 0.177–0.182 → 0.104–0.110 | 1.00 |
| cFMPE 3M | fr3_5d | −8.3 × 10⁻⁵ ± 6.0 × 10⁻⁶ | tie | +0.46 | +0.06 | 0.165 → 0.102 | 1.00 |

- **Err_post.** Midpoint is lower on all eight checkpoints, by 6 to 14 standard errors. The gain is about
  1 % of Err_post on `fr3_6d` and 4 % on `fr3_5d`. Under the criterion's 5 × 10⁻⁴ rule, all eight are ties.
- **Pose accuracy.** Midpoint is worse on all eight, by about 45 to 60 standard errors in median position
  error. Success at 1 mm / 1° falls by 38 to 48 %. Midpoint is also worse on the other pose metrics:
  - position p95: `fr3_6d` FMPE 6.8 → 8.1 mm, `fr3_5d` FMPE 5.4 → 6.2–6.5 mm;
  - success at 10 mm / 5°: 0.8 to 2.2 points lower;
  - joint-limit violation: `fr3_6d` FMPE 0.048 → 0.054, `fr3_5d` FMPE 0.034 → 0.041.
- **Err_resim.** Midpoint is lower on `fr3_6d`. On `fr3_5d` the direction differs between checkpoints.
- **Coverage.** Unchanged (0.986 → 0.987 on `fr3_6d`, 0.978 → 0.979 on `fr3_5d`).
- **Time.** Equal: both solvers use 64 network evaluations, 294–312 s per 10⁶ samples, ratio 0.95–1.00.
- **Divergence.** None in any of the 16 runs: no non-finite samples and no joint beyond 10 rad.

**Decision (pre-registered rule): Euler × 64.** None of the six FMPE checkpoints passes the rule: Err_post
is lower on every one, but the median position error is higher on every one. Parts 2 and 3 use Euler × 64.
Midpoint fits the posterior slightly better as a distribution, but each sample lands farther from the
target pose, at the same cost. This repeats the validation-only result of November on the 50-epoch models,
now on the Task 1 checkpoints and on test.

**Reproduction of Task 1.** The Euler × 64 re-run scores the same poses with the same ground truth
(`gt_sha256` equal), but its per-pose values differ, so the draws are not the same. The comparison with
Task 1 is therefore unpaired. Err_post here differs from Task 1 by −0.1 % to +1.7 % on test and by −0.4 %
to +2.6 % on validation. Each difference is within 2 standard errors of the sampling noise. Still, 10 of
the 12 are higher here, so a small shift of about 1 % between the two machines cannot be ruled out. Every
Task 2 comparison is made within this machine, so the shift does not enter any decision. Task 2 numbers
should not be mixed with Task 1 numbers in one table. Sampling takes about 2.9 times as long here as in
Task 1 (294–312 s against 100–113 s per 10⁶ samples).

### Part 2

All runs finished on 2026-12-06/07 at Euler × 64, with the verified ground truth:

- validation: 4 seed-0 checkpoints × 4 settings, plus calibration of all 5 settings;
- tail stress test: the two FMPE seed-0 checkpoints;
- test: scale 0.25 on all 8 checkpoints, plus calibration of scale 1.0 and 0.25 on all 8.

Full tables: `metrics/analysis/fr3_task2_part2-val.{md,csv}`, `fr3_task2_part2-test.{md,csv}`; selection in
`fr3_task2_part2_selection.json`.

**Validation and selection.** No setting lowers Err_post on any of the four model–task groups:

- **Scaling** x(0) raises Err_post in every group. At scale 0.75 it rises by 2.2 to 6.5 times. At scale 0.25
  it rises by 25 to 157 times.
- **Truncation at 4.5** leaves Err_post unchanged within noise on all four (paired Δ Err_post between
  −4 × 10⁻⁵ and +8 × 10⁻⁵, each under 1.3 standard errors). It lowers the median position error on all
  four, by 0.008 to 0.022 mm (about 0.5–1 %). The decrease is beyond 2 standard errors on two of them, FMPE
  `fr3_5d` and cFMPE `fr3_6d`. Calibration moves by at most 0.02, in both directions. So removing the tail
  starts slightly improves the pose of the typical sample, but by far too little to matter, and it does
  not change the posterior.

By the rule, scale 1.0 stays for every model and task. Scale 0.25 has the highest success at 1 mm / 1° in
all four groups, so it was run on test as a separate row.

**Test, scale 0.25 against scale 1.0.** FMPE rows are the mean ± standard deviation over the three seeds.

| model | task | Err_post | median pos. (mm) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage |
|---|---|---|---|---|---|---|---|
| FMPE α = 1 3M | fr3_6d | 0.0130 ± 0.0001 → 0.444 ± 0.002 | 2.44 ± 0.01 → 1.99 ± 0.02 | 0.099 → 0.155 ± 0.004 | 0.941 → 0.985 | 0.048 → 0.009 | 0.986 → 0.407 |
| cFMPE 3M | fr3_6d | 0.0182 → 0.456 | 3.04 → 2.03 | 0.079 → 0.172 | 0.894 → 0.975 | 0.053 → 0.008 | 0.975 → 0.396 |
| FMPE α = 1 3M | fr3_5d | 0.00168 ± 0.00004 → 0.279 ± 0.001 | 1.90 ± 0.02 → 1.52 ± 0.02 | 0.180 → 0.273 ± 0.006 | 0.961 → 0.988 | 0.034 → 0.007 | 0.978 → 0.301 |
| cFMPE 3M | fr3_5d | 0.00229 → 0.282 | 2.16 → 1.42 | 0.165 → 0.314 | 0.944 → 0.986 | 0.036 → 0.007 | 0.974 → 0.300 |

Calibration on test:

| setting | marginal signed error | joint signed error | verdict | spread / ground truth | poses too narrow |
|---|---|---|---|---|---|
| scale 1.0 | −0.005 to −0.009 | −0.004 to −0.017 (cFMPE `fr3_6d`: −0.042) | calibrated (cFMPE `fr3_6d` joint: over-confident) | 0.99 | 0 |
| scale 0.25 | −0.26 to −0.27 | −0.44 to −0.47 | over-confident, all 8 | 0.53–0.59 | 0.89–0.98 |

- **The accuracy gain is real and consistent.** At scale 0.25 the median position error falls on every
  checkpoint (paired: −0.29 to −0.37 mm for FMPE, −0.65 and −0.89 mm for cFMPE). Success at 1 mm / 1° rises
  by 1.5 to 2.2 times, and joint-limit violations fall by 4.4 to 6.7 times. The seed spread is far smaller
  than these changes.
- **The price is the posterior.** Coverage falls from 0.97–0.99 to 0.30–0.41. Both marginal and joint
  calibration become strongly over-confident, and the samples cover about half the spread of the ground
  truth. Scale 0.25 gives better single IK solutions, but it no longer samples the posterior that the
  benchmark scores.
- **cFMPE gains the most.** Its pose accuracy at scale 1.0 is behind FMPE's. At scale 0.25 it reaches or
  passes FMPE's: median position 2.03 against 1.99 mm on `fr3_6d`, and 1.42 against 1.52 mm on `fr3_5d`.
- **Time is unchanged**: 294–314 s per 10⁶ samples.

**Diverged samples.** None in any normal run of Part 2: 20 validation and 8 test evaluations, no
non-finite sample and no joint beyond 10 rad. In the tail stress test (500k draws with |x(0)| > 4.5 per
task), no sample is non-finite. 13 (`fr3_6d`) and 4 (`fr3_5d`) are finite with a joint beyond 10 rad. At
scale 1.0, 0.5 % of draws start in this region, so these amount to about 1.3 × 10⁻⁷ and 4 × 10⁻⁸ of all
samples. Truncation at 4.5 removes these starts, and scale 0.75 makes them about 700 times rarer. Task 1's
stress test, on an earlier `fr3_6d` FMPE model (`fr3_6d_fmpe_s0`), found 32 non-finite samples in 500k
tail draws. The 300-epoch checkpoints produce none.

**Conclusion for criterion 2.** With these models, the tails of the base Gaussian cause no problem worth
correcting. Truncation is harmless, and its only effect, a pose gain of about 1 %, is negligible. Shrinking the Gaussian trades posterior fidelity
for per-sample accuracy: it is useful when one good IK solution is wanted, and wrong when the posterior
is. The benchmark setting stays at scale 1.0.

One validation reading was not confirmed on test. cFMPE `fr3_5d` at scale 1.0 was over-confident in
joint coverage on validation (−0.064, 200 poses) and is calibrated on test (−0.016, 1000 poses).

### Part 3

**Grid (validation, FMPE seed 0, Euler × 64), run on 2026-12-07.** Full table:
`metrics/analysis/fr3_task2_part3-grid.{md,csv}`; selection in `fr3_task2_part3_selection.json`.

Every fine-tune started from the right weights and data. The data sha256 matched the record, and the
validation loss before fine-tuning equalled the run's last logged value (3.201398 on `fr3_6d`, 4.510596 on
`fr3_5d`). One epoch takes about 20 s here, and the one-off times are 40 s (1 epoch), 118 s (5) and 413 s
(20), each including the lr-0 epoch.

Differences are fine-tuned − checkpoint, paired, mean ± standard error.

| task | epochs | start lr | val loss after (before: 3.20140 / 4.51060) | Err_post | Δ Err_post | Δ median pos. (mm) | success 1 mm/1° |
|---|---|---|---|---|---|---|---|
| fr3_6d | checkpoint | – | – | 0.01316 | – | – | 0.105 |
| fr3_6d | 1 | 10⁻⁵ | 3.20170 | 0.01309 | −7.4 × 10⁻⁵ ± 5.4 × 10⁻⁵ | +0.040 ± 0.009 | 0.102 |
| fr3_6d | 1 | 10⁻⁴ | 3.20696 | 0.01352 | +3.6 × 10⁻⁴ ± 1.6 × 10⁻⁴ | +0.229 ± 0.023 | 0.086 |
| fr3_6d | 5 | 10⁻⁵ | 3.20148 | 0.01318 | +1.6 × 10⁻⁵ ± 7.7 × 10⁻⁵ | +0.012 ± 0.009 | 0.103 |
| fr3_6d | 5 | 10⁻⁴ | 3.20702 | 0.01342 | +2.6 × 10⁻⁴ ± 1.4 × 10⁻⁴ | +0.107 ± 0.019 | 0.093 |
| fr3_6d | 20 | 10⁻⁵ | 3.20113 | 0.01315 | −6 × 10⁻⁶ ± 5.7 × 10⁻⁵ | −0.005 ± 0.009 | 0.107 |
| fr3_6d | 20 | 10⁻⁴ | 3.20207 | 0.01316 | +6 × 10⁻⁷ ± 1.5 × 10⁻⁴ | −0.001 ± 0.014 | 0.107 |
| fr3_5d | checkpoint | – | – | 0.001753 | – | – | 0.192 |
| fr3_5d | 1 | 10⁻⁵ | 4.51118 | 0.001751 | −2.5 × 10⁻⁶ ± 1.1 × 10⁻⁵ | +0.027 ± 0.007 | 0.186 |
| fr3_5d | 1 | 10⁻⁴ | 4.51773 | 0.001816 | +6.2 × 10⁻⁵ ± 2.8 × 10⁻⁵ | +0.150 ± 0.015 | 0.164 |
| fr3_5d | 5 | 10⁻⁵ | 4.51088 | 0.001755 | +1.1 × 10⁻⁶ ± 1.0 × 10⁻⁵ | +0.015 ± 0.006 | 0.188 |
| fr3_5d | 5 | 10⁻⁴ | 4.51534 | 0.001794 | +4.1 × 10⁻⁵ ± 2.2 × 10⁻⁵ | +0.033 ± 0.011 | 0.185 |
| fr3_5d | 20 | 10⁻⁵ | 4.51022 | 0.001759 | +5.6 × 10⁻⁶ ± 9.1 × 10⁻⁶ | −0.002 ± 0.005 | 0.192 |
| fr3_5d | 20 | 10⁻⁴ | 4.51091 | 0.001781 | +2.8 × 10⁻⁵ ± 2.0 × 10⁻⁵ | −0.016 ± 0.010 | 0.194 |

- **No setting lowers Err_post beyond 2 standard errors**, on either task.
- **A short schedule with the higher learning rate makes the model worse.** At 1 epoch and lr 10⁻⁴,
  Err_post is higher by more than 2 standard errors on both tasks, and the median position error rises
  by 0.15–0.23 mm. A start lr of 10⁻⁴ pushes the converged model out of its minimum. The shorter the
  schedule, the less of the way back it finds: the validation loss rises by 0.005–0.007 after 1 and 5
  epochs, and by 0.0003–0.0007 after 20 epochs.
- **The low learning rate leaves the model where it was.** With lr 10⁻⁵ the validation loss returns to
  within 0.0006 of its start. After 20 epochs it is 0.0003–0.0004 lower, the only decrease in the grid.
  Err_post and pose do not move beyond noise.
- **Pose after short schedules.** Even at lr 10⁻⁵, the 1- and 5-epoch settings leave the median position
  error 0.01–0.04 mm higher. This is beyond 2 standard errors on 1 epoch for both tasks and on 5 epochs
  for `fr3_5d`.

**Selection (pre-registered rule): 1 epoch, start lr 10⁻⁵, for both tasks.** It has the lowest validation
Err_post, but it does not beat the checkpoint (Δ −7.4 × 10⁻⁵ ± 5.4 × 10⁻⁵ on `fr3_6d`, −2.5 × 10⁻⁶ ±
1.1 × 10⁻⁵ on `fr3_5d`). Its median position error is worse than the checkpoint's by about 4 standard
errors on both tasks (+0.040 and +0.027 mm). The rule picks by Err_post alone, so here it picks by noise. As written, the setting is run on
test.

**Test (1 epoch, start lr 10⁻⁵, all 8 checkpoints, Euler × 64), run on 2026-12-07.** Full tables:
`metrics/analysis/fr3_task2_part3-test.{md,csv}`. "Before" is each checkpoint's Part 1 test result; the
fine-tuned run scores the same poses from the same x(0) draws.

All six new fine-tunes started from the right weights and data: the data sha256 matched the record, and
the validation loss before fine-tuning equalled each run's last logged value to 10⁻⁶. The two FMPE seed-0
fine-tunes are the grid's.

Fine-tuned − checkpoint, paired, mean ± standard error. FMPE ranges are over the three seeds.

| model | task | Δ Err_post (paired) | criterion | Δ median pos. (mm) | Δ median rot./axis (°) | success 1 mm/1°, before → after | Δ val loss |
|---|---|---|---|---|---|---|---|
| FMPE α = 1 3M | fr3_6d | −2.7 × 10⁻⁵ to +2.9 × 10⁻⁵ (± 3 × 10⁻⁵) | tie | +0.030 to +0.040 (± 0.004) | +0.009 to +0.010 | 0.099 → 0.095 | −0.0002 to +0.0005 |
| cFMPE 3M | fr3_6d | +8.1 × 10⁻⁵ ± 4.0 × 10⁻⁵ | tie | +0.027 ± 0.005 | +0.007 | 0.079 → 0.077 | +0.0010 |
| FMPE α = 1 3M | fr3_5d | −1.0 × 10⁻⁵ to 0 (± 5 × 10⁻⁶) | tie | +0.034 to +0.038 (± 0.003) | +0.004 to +0.005 | 0.180 → 0.173 | +0.0005 to +0.0007 |
| cFMPE 3M | fr3_5d | +8.0 × 10⁻⁶ ± 7.7 × 10⁻⁶ | tie | +0.029 ± 0.004 | +0.004 | 0.165 → 0.160 | +0.0002 |

FMPE, mean ± standard deviation over the three seeds:

| task | state | Err_post | median pos. (mm) | success 1 mm/1° | coverage |
|---|---|---|---|---|---|
| fr3_6d | checkpoint | 0.01304 ± 0.00014 | 2.435 ± 0.009 | 0.0993 ± 0.0004 | 0.9859 |
| fr3_6d | fine-tuned | 0.01305 ± 0.00014 | 2.470 ± 0.014 | 0.0953 ± 0.0006 | 0.9859 |
| fr3_5d | checkpoint | 0.001677 ± 0.000035 | 1.903 ± 0.017 | 0.1797 ± 0.0021 | 0.9776 |
| fr3_5d | fine-tuned | 0.001671 ± 0.000033 | 1.937 ± 0.017 | 0.1730 ± 0.0023 | 0.9777 |

- **Err_post does not change.** All eight are ties under the criterion. In the paired difference, seven of
  the eight are within 2 standard errors. cFMPE `fr3_6d` is higher by 2.0 standard errors, which is 0.4 %
  of its Err_post. The validation gain of the selected setting on `fr3_6d` (−7.4 × 10⁻⁵) does not appear on
  test, as expected of a difference within noise.
- **Pose is slightly worse on all eight.** The median position error rises by 0.027 to 0.040 mm (1–2 %),
  5 to 13 standard errors. The median rotation or axis error rises on all eight too, and success at
  1 mm / 1° falls by 2.7 to 4.0 % (relative). Validation predicted this: on FMPE seed 0 the rise was +0.040
  (`fr3_6d`) and +0.027 mm (`fr3_5d`) on validation, +0.039 and +0.034 mm on test. A likely reading: the
  restart at 10⁻⁵ adds some optimizer noise to a model whose original schedule had annealed to 0, and one
  epoch is too short to anneal it again. The grid's 20-epoch runs at 10⁻⁵ came back to the checkpoint's
  pose.
- **Unchanged:** coverage (within 0.0002), joint-limit violation (within 0.0003) and sampling time
  (294–314 s per 10⁶ samples). Err_resim moves by −2 to +9 %, in no common direction.
- **Divergence:** none, no non-finite sample and no joint beyond 10 rad in any of the 8 runs.
- **Cost:** 39–42 s of fine-tuning per checkpoint (lr-0 epoch included), plus about 6 s to rebuild the
  data.

**Conclusion for criterion 3.** Optimising the trained models for a few more steps with their own loss
and data does not improve them. The checkpoints sit in a minimum of their training loss:
- a low learning rate leaves them there;
- a higher one pushes them out, and they come back only with a long schedule.

The setting chosen on validation by the pre-registered rule is a tie on Err_post and slightly worse on
pose on all eight test checkpoints. The benchmark keeps the Task 1 checkpoints.

This holds for training on the data the models were trained on. Training on new data was tried
afterwards, as Part 3b.

### Part 3b (post hoc): fine-tuning on new data

**Validation (FMPE seed 0, Euler × 64), run on 2026-12-07.** Full table:
`metrics/analysis/fr3_task2_part3b-val.{md,csv}`; selection in `fr3_task2_part3b_selection.json`.

All four fine-tunes started from the right weights and data: the data sha256 matched the record, and the
validation loss before fine-tuning equalled the run's last logged value. Each drew 20 new training sets of
10⁶ samples (data seeds 100–119), so both learning rates of a task see the same data. The 40 sets (20 per
task) have distinct sha256, none equal to the run's own. One fine-tune took about 505 s, about 90 s of
which went to drawing the data.

"own" is the Part 3 grid run with the same schedule (the control), "new" the run on new data.
Differences are fine-tuned − checkpoint, paired, mean ± standard error.

| task | data | start lr | val loss after (before: 3.20140 / 4.51060) | Err_post | Δ Err_post | Δ median pos. (mm) | success 1 mm/1° | joint-limit viol. |
|---|---|---|---|---|---|---|---|---|
| fr3_6d | checkpoint | – | – | 0.01316 | – | – | 0.105 | 0.043 |
| fr3_6d | own | 10⁻⁴ | 3.20207 | 0.01316 | +6 × 10⁻⁷ ± 1.5 × 10⁻⁴ | −0.001 ± 0.014 | 0.107 | 0.044 |
| fr3_6d | new | 10⁻⁴ | 3.19234 | 0.01217 | −9.8 × 10⁻⁴ ± 2.1 × 10⁻⁴ | −0.018 ± 0.015 | 0.107 | 0.049 |
| fr3_6d | own | 10⁻⁵ | 3.20113 | 0.01315 | −6 × 10⁻⁶ ± 5.7 × 10⁻⁵ | −0.005 ± 0.009 | 0.107 | 0.044 |
| fr3_6d | new | 10⁻⁵ | 3.19668 | 0.01268 | −4.8 × 10⁻⁴ ± 1.4 × 10⁻⁴ | −0.013 ± 0.008 | 0.107 | 0.049 |
| fr3_5d | checkpoint | – | – | 0.001753 | – | – | 0.192 | 0.032 |
| fr3_5d | own | 10⁻⁴ | 4.51091 | 0.001781 | +2.8 × 10⁻⁵ ± 2.0 × 10⁻⁵ | −0.016 ± 0.010 | 0.194 | 0.032 |
| fr3_5d | new | 10⁻⁴ | 4.50785 | 0.001651 | −1.02 × 10⁻⁴ ± 3.5 × 10⁻⁵ | −0.044 ± 0.010 | 0.200 | 0.034 |
| fr3_5d | own | 10⁻⁵ | 4.51022 | 0.001759 | +5.6 × 10⁻⁶ ± 9.1 × 10⁻⁶ | −0.002 ± 0.005 | 0.192 | 0.031 |
| fr3_5d | new | 10⁻⁵ | 4.50858 | 0.001689 | −6.4 × 10⁻⁵ ± 2.0 × 10⁻⁵ | −0.014 ± 0.005 | 0.195 | 0.034 |

- **New data lowers Err_post** on both tasks at both learning rates, each beyond 2 standard errors:
  - `fr3_6d`: by 7.5 % at lr 10⁻⁴ and 3.6 % at 10⁻⁵. At 10⁻⁴ the decrease (9.8 × 10⁻⁴) is also beyond
    the criterion's 5 × 10⁻⁴ tie threshold, the first Task 2 change that is.
  - `fr3_5d`: by 5.8 % and 3.7 %.
- **The data makes the difference, not the schedule.** The same schedule on the run's own data changes
  nothing beyond 2 standard errors. Paired against it, new data lowers Err_post by 9.9 × 10⁻⁴ ± 2.3 × 10⁻⁴
  and 4.7 × 10⁻⁴ ± 1.4 × 10⁻⁴ on `fr3_6d`, and by 1.30 × 10⁻⁴ ± 3.1 × 10⁻⁵ and 7.0 × 10⁻⁵ ± 2.1 × 10⁻⁵ on
  `fr3_5d`.
- **Validation loss.** It falls by 0.009 and 0.005 on `fr3_6d` and by 0.003 and 0.002 on `fr3_5d`. The
  own-data runs end within 0.0007 of the start. The task with the larger train–validation gap (`fr3_6d`)
  gains more.
- **Pose is never worse.** The median position error falls on all four, beyond 2 standard errors on
  `fr3_5d` (−0.044 mm at 10⁻⁴, −0.014 mm at 10⁻⁵). There, success at 1 mm / 1° rises from 0.192 to 0.200.
- **Side effect: more samples outside the joint limits.** Joint-limit violation rises on all four new-data
  runs, paired per pose:
  - `fr3_6d`: 0.043 → 0.049, by 0.0055 ± 0.0006 and 0.0060 ± 0.0005;
  - `fr3_5d`: 0.032 → 0.034, by 0.0026 ± 0.0004 and 0.0027 ± 0.0003;
  - own-data runs: by 0.0005, at most 2 standard errors.

  Coverage rises slightly (0.986 → 0.987 and 0.977 → 0.978). The rule does not use joint limits, but
  success at 1 mm / 1° counts a violation as a failure, and it does not fall. The prior is uniform within
  the joint limits, so every training sample lies inside them. A possible reading, not tested here: the
  model trained on new data spreads its samples slightly wider, and more of them cross the limits.

**Selection (rule written before the runs): 20 epochs, start lr 10⁻⁴, on new data, for both tasks.** Both
settings pass on both tasks, and 10⁻⁴ has the lower Err_post. By the rule, this setting runs on test on all
four checkpoints of each task, fine-tuned on the same new data (data seeds 100–119).

**Test (20 epochs, start lr 10⁻⁴, new data, all 8 checkpoints, Euler × 64), run on 2026-12-07.** Full
tables: `metrics/analysis/fr3_task2_part3b-test.{md,csv}`. "Before" is each checkpoint's Part 1 test
result. All six new fine-tunes started from the right weights and data, as in validation.

Fine-tuned − checkpoint, paired, mean ± standard error; FMPE ranges are over the three seeds.

| model | task | Δ Err_post (paired) | relative | criterion | Δ median pos. (mm) | Δ Err_resim | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α = 1 3M | fr3_6d | −7.6 to −9.5 × 10⁻⁴ (± 1.1 × 10⁻⁴) | −5.9 to −7.3 % | better | −0.030 to −0.043 (± 0.007) | +20 to +26 % | 0.099 → 0.101–0.103 | 0.941 → 0.935–0.936 | 0.048 → 0.053–0.054 | 0.986 → 0.987 |
| cFMPE 3M | fr3_6d | −1.45 × 10⁻³ ± 1.9 × 10⁻⁴ | −7.9 % | better | −0.038 ± 0.010 | +21 % | 0.079 → 0.082 | 0.894 → 0.886 | 0.053 → 0.062 | 0.975 → 0.979 |
| FMPE α = 1 3M | fr3_5d | −0.90 to −1.18 × 10⁻⁴ (± 2 × 10⁻⁵) | −5.4 to −6.9 % | tie | −0.029 to −0.043 (± 0.005) | +1 to +19 % | 0.177–0.182 → 0.185–0.187 | 0.960–0.962 → 0.957–0.959 | 0.033–0.035 → 0.036–0.038 | 0.978 → 0.979 |
| cFMPE 3M | fr3_5d | −1.92 × 10⁻⁴ ± 3 × 10⁻⁵ | −8.4 % | tie | −0.030 ± 0.006 | +14 % | 0.165 → 0.169 | 0.944 → 0.939 | 0.036 → 0.042 | 0.974 → 0.976 |

FMPE, mean ± standard deviation over the three seeds:

| task | state | Err_post | median pos. (mm) | success 1 mm/1° | joint-limit viol. |
|---|---|---|---|---|---|
| fr3_6d | checkpoint | 0.01304 ± 0.00014 | 2.435 ± 0.009 | 0.0993 ± 0.0004 | 0.0485 ± 0.0001 |
| fr3_6d | new data | 0.01217 ± 0.00011 | 2.400 ± 0.014 | 0.1027 ± 0.0012 | 0.0535 ± 0.0003 |
| fr3_5d | checkpoint | 0.001677 ± 0.000035 | 1.903 ± 0.017 | 0.1797 ± 0.0021 | 0.0338 ± 0.0007 |
| fr3_5d | new data | 0.001576 ± 0.000021 | 1.867 ± 0.013 | 0.1859 ± 0.0014 | 0.0370 ± 0.0007 |

- **Err_post falls on all eight checkpoints**, by 5.4 to 8.4 %, each by 5 to 9 standard errors. On
  `fr3_6d` the decrease is beyond the criterion's 5 × 10⁻⁴ tie threshold on all four. On `fr3_5d`, whose
  Err_post is about 8 times smaller, it is a tie under that rule. The FMPE three-seed mean falls by 6.7 %
  (`fr3_6d`) and 6.0 % (`fr3_5d`), about six and three times the seed standard deviation. Validation
  predicted this (FMPE seed 0: −7.5 % and −5.8 % on validation, −6.9 % and −5.4 % on test).
- **The typical sample is closer to the target.** The median position error falls on all eight, by
  0.029–0.043 mm (1.2–2.3 %), beyond 2 standard errors. The median rotation or axis error falls beyond 2
  standard errors on four and does not rise beyond 2 standard errors on any. Success at 1 mm / 1° rises on all eight.
- **More samples land far off.** The tail moves the other way:
  - Err_resim (a mean over poses) rises by 14–26 % on six checkpoints, beyond 2 standard errors; on FMPE
    `fr3_5d` seeds 0 and 1 the rise is within noise. Its median rises only 2–11 %, so a minority of poses
    or samples drives it. The Part 3 fine-tunes on the run's own data left Err_resim unchanged.
  - Success at 10 mm / 5° falls by 0.3–0.8 points on all eight.
  - Joint-limit violation rises on all eight, by 9–18 % (paired, 15 to 21 standard errors).
  - Coverage rises slightly on all eight (by 0.001–0.003, beyond 2 standard errors).

  Together this reads as a slightly wider sample distribution: closer to the ground-truth posterior
  (Err_post, coverage) and centred closer to the target, but with more samples in the tails and across the
  joint limits.
- **cFMPE gains the most**, as its validation loss suggested (−0.020 on `fr3_6d` and −0.011 on `fr3_5d`,
  against −0.009 and −0.003 to −0.005 for FMPE). It also shows the largest rise in joint-limit violations.
- **Unchanged:** no divergence (no non-finite sample, no joint beyond 10 rad); sampling time (294–320 s
  per 10⁶ samples).
- **Cost:** 501–517 s of fine-tuning per checkpoint on this laptop, of which about 90 s draw the data.

**Conclusion for Part 3b.** The 3M checkpoints are limited by their fixed training set. Twenty more
epochs on new samples from the same simulator lower Err_post by 5–8 % on every checkpoint, and bring the
typical sample closer to its target. The same twenty epochs on the old data change nothing. For
comparison, Task 1 Part D's 10M model (one seed, `fr3_6d` FMPE) was 3.2 % below the 3M three-seed mean, at
about three times the parameters and a full 300-epoch training run.

The price is a wider tail: higher Err_resim, lower success at 10 mm / 5°, and more joint-limit
violations. Whether the fine-tuned checkpoints should replace the Task 1 ones is not decided by any rule
here. It depends on which metric the benchmark puts first. The finding that does not depend on it: the
training setup (10⁶ fixed samples, 300 epochs) holds these models back, and drawing new data during
training is cheap.

### Part 3c (post hoc): refinement of the samples

**Validation (FMPE seed 0, Euler × 64), run on 2026-12-07.** Full table:
`metrics/analysis/fr3_task2_part3c-val.{md,csv}`; selection in `fr3_task2_part3c_selection.json`.

The raw samples are those of the Part 1 validation results: every per-pose Err_post and median position
error is identical (difference 0). Differences are variant − raw, paired, mean ± standard error.

| task | variant | Err_post | Δ Err_post | median pos. (mm) | pos. p95 (mm) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ |
|---|---|---|---|---|---|---|---|---|---|---|
| fr3_6d | raw | 0.01316 | – | 2.33 | 6.60 | 0.105 | 0.946 | 0.043 | 0.9855 | – |
| fr3_6d | clamp | 0.01316 | +4.7 × 10⁻⁶ ± 1.7 × 10⁻⁶ | 2.35 | 7.34 | 0.106 | 0.969 | 0 | 0.9856 | 0.4 |
| fr3_6d | DLS 1 step, λ 10⁻¹ | 0.01220 | −9.6 × 10⁻⁴ ± 0.9 × 10⁻⁴ | 0.013 | 0.38 | 0.955 | 0.981 | 0 | 0.9870 | 2.5 |
| fr3_6d | DLS 10 steps, λ 10⁻³ | 0.01037 | −2.79 × 10⁻³ ± 0.45 × 10⁻³ | < 10⁻⁶ | 0.0003 | 0.965 | 0.983 | 0 | 0.9893 | 16.0 |
| fr3_6d | DLS 10 steps, λ 10⁻¹ (chosen) | 0.01173 | −1.43 × 10⁻³ ± 0.15 × 10⁻³ | < 10⁻⁶ | 0.056 | 0.968 | 0.985 | 0 | 0.9878 | 15.5 |
| fr3_5d | raw | 0.001753 | – | 1.84 | 5.18 | 0.192 | 0.964 | 0.032 | 0.9765 | – |
| fr3_5d | clamp | 0.001753 | +5 × 10⁻⁸ ± 14 × 10⁻⁸ | 1.85 | 5.55 | 0.192 | 0.983 | 0 | 0.9765 | 0.5 |
| fr3_5d | DLS 1 step, λ 10⁻¹ | 0.001733 | −2.0 × 10⁻⁵ ± 0.3 × 10⁻⁵ | 0.006 | 0.15 | 0.971 | 0.988 | 0 | 0.9765 | 2.9 |
| fr3_5d | DLS 10 steps, λ 10⁻³ | 0.001598 | −1.55 × 10⁻⁴ ± 0.40 × 10⁻⁴ | < 10⁻⁶ | < 10⁻⁶ | 0.977 | 0.990 | 0 | 0.9767 | 15.9 |
| fr3_5d | DLS 10 steps, λ 10⁻¹ (chosen) | 0.001712 | −4.2 × 10⁻⁵ ± 0.7 × 10⁻⁵ | < 10⁻⁶ | 0.018 | 0.979 | 0.991 | 0 | 0.9765 | 15.2 |

- **Clamp** removes every joint-limit violation and raises success at 10 mm / 5° by 2.2 points (`fr3_6d`)
  and 1.9 points (`fr3_5d`): a violating sample used to count as a failure. Success at 1 mm / 1° hardly
  moves. Clamping moves the pose of the clamped samples, so their position error grows: the p95 rises by
  0.4–0.7 mm and Err_resim almost doubles. Err_post and coverage do not change in any way that matters
  (6d: +4.7 × 10⁻⁶, 2.8 standard errors, 0.04 %).
- **DLS** puts almost every sample on its target. After one step at λ = 10⁻¹, success at 1 mm / 1°
  rises from 0.105 to 0.955 (`fr3_6d`) and from 0.192 to 0.971 (`fr3_5d`); after ten steps the median
  pose error is below 10⁻⁶ mm. Err_post falls on all 15 settings, beyond 2 standard errors, and coverage
  rises slightly on `fr3_6d`. The smaller λ, the larger the Err_post gain (6d: −21 % at λ = 10⁻³, −11 %
  at 10⁻¹). But a small λ also sends a few samples far from their target (Err_resim, a mean, rises up to
  4.7 times at λ = 10⁻³ and 2 times at 10⁻²), which costs success. At λ = 10⁻¹ Err_resim stays within
  10 % (`fr3_6d`) and 21 % (`fr3_5d`) of raw, and after ten steps it is 8 % and 12 % below raw.
- **What is left.** About 3 % of the samples (2 % on `fr3_5d`) still miss 1 mm / 1° after ten steps;
  about half of these are within 10 mm / 5°.
- **Time.** About 1.5 s per step per 10⁶ samples, against about 300 s for drawing them.

**Selection (rule written before the runs): 10 steps, λ = 10⁻¹, for both tasks.** It has the highest
success at 1 mm / 1° on both tasks, and no other setting ties with it within 2 standard errors. By the rule,
it runs on test, with clamp, on all 16 checkpoints.

**Test (clamp, and DLS 10 steps at λ = 10⁻¹; all 16 checkpoints, Euler × 64), run on 2026-12-07/08.** Full
tables: `metrics/analysis/fr3_task2_part3c-test.{md,csv}`. Each model's raw samples are those of its Part 1
(Task 1 checkpoints) or Part 3b (fine-tunes) test result: on all 16, every per-pose Err_post and median
position error is identical (difference 0).

Variant − raw, paired per pose. Ranges are over the 8 checkpoints of each task (4 Task 1, 4 Part 3b). Every
difference is beyond 2 standard errors unless the cell says otherwise.

| task | variant | Δ success 1 mm/1° (points) | Δ success 10 mm/5° (points) | Δ Err_post | Δ Err_resim | joint-limit viol. | Δ coverage | s per 10⁶ |
|---|---|---|---|---|---|---|---|---|
| fr3_6d | clamp | +0.01 to +0.04 | +2.1 to +2.7 | +1.1 to +1.3 × 10⁻⁵ (+0.1 %) | +38 to +61 % | 0.048–0.062 → 0 | +0.0001 to +0.0002 | 0.1 |
| fr3_6d | DLS | +85.6 to +87.9 | FMPE +4.3 to +4.6; cFMPE +8.5, +8.9 | −1.4 to −2.3 × 10⁻³ (−11 to −13 %) | FMPE −32 to −36 % (within 2 SE); cFMPE −38, −43 % | 0.048–0.062 → 0 | FMPE +0.003; cFMPE +0.009 | 15 |
| fr3_5d | clamp | +0.05 to +0.09 | +1.8 to +2.1 | +2 to +6 × 10⁻⁷ (+0.02 %; within 2 SE on one) | +50 to +99 % | 0.033–0.042 → 0 | +0.00002 to +0.00004 | 0.1 |
| fr3_5d | DLS | +78.8 to +80.9 | FMPE +2.9 to +3.2; cFMPE +4.4, +4.8 | −5.3 to −8.1 × 10⁻⁵ (−3.1 to −3.9 %) | −19 to +28 %: within 2 SE on five, higher on two, lower on one | 0.033–0.042 → 0 | +0.0002 to +0.0003 | 14 |

FMPE, mean ± standard deviation over the three seeds (cFMPE, one seed, in the full tables):

| task | checkpoint | variant | Err_post | success 1 mm/1° | success 10 mm/5° |
|---|---|---|---|---|---|
| fr3_6d | Task 1 | raw | 0.01304 ± 0.00014 | 0.0993 ± 0.0004 | 0.9405 ± 0.0001 |
| fr3_6d | Task 1 | clamp | 0.01306 ± 0.00014 | 0.0996 ± 0.0004 | 0.9656 ± 0.0004 |
| fr3_6d | Task 1 | DLS | 0.01155 ± 0.00014 | 0.9640 ± 0.0005 | 0.9839 ± 0.0003 |
| fr3_6d | Part 3b | raw | 0.01217 ± 0.00011 | 0.1027 ± 0.0012 | 0.9356 ± 0.0004 |
| fr3_6d | Part 3b | clamp | 0.01218 ± 0.00011 | 0.1031 ± 0.0012 | 0.9626 ± 0.0005 |
| fr3_6d | Part 3b | DLS | 0.01071 ± 0.00008 | 0.9604 ± 0.0005 | 0.9816 ± 0.0002 |
| fr3_5d | Task 1 | raw | 0.001677 ± 0.000035 | 0.1797 ± 0.0021 | 0.9607 ± 0.0010 |
| fr3_5d | Task 1 | clamp | 0.001678 ± 0.000035 | 0.1805 ± 0.0022 | 0.9802 ± 0.0007 |
| fr3_5d | Task 1 | DLS | 0.001623 ± 0.000035 | 0.9768 ± 0.0004 | 0.9901 ± 0.0001 |
| fr3_5d | Part 3b | raw | 0.001576 ± 0.000021 | 0.1859 ± 0.0014 | 0.9576 ± 0.0010 |
| fr3_5d | Part 3b | clamp | 0.001576 ± 0.000021 | 0.1868 ± 0.0013 | 0.9785 ± 0.0007 |
| fr3_5d | Part 3b | DLS | 0.001521 ± 0.000021 | 0.9748 ± 0.0004 | 0.9888 ± 0.0001 |

- **Clamp** behaves as on validation, on all 16. It removes every joint-limit violation and raises success at
  10 mm / 5° by 1.8–2.7 points. Success at 1 mm / 1° hardly moves. Err_post rises by about 10⁻⁵ on `fr3_6d`
  (0.1 %, beyond 2 standard errors, but about 40 times below the criterion's tie threshold) and by less than 10⁻⁶
  on `fr3_5d` (0.02 %). Err_resim rises by 38–99 %: clamping moves the pose of the clamped samples.
- **DLS** improves every success measure and Err_post on all 16. Success at 1 mm / 1° goes from 0.08–0.10 to
  0.95–0.96 (`fr3_6d`) and from 0.16–0.19 to 0.97–0.98 (`fr3_5d`). Success at 10 mm / 5° goes to
  0.975–0.984 and 0.986–0.990. Err_post falls by 11–13 % on `fr3_6d` (beyond the 5 × 10⁻⁴ tie threshold on
  all eight) and by 3–4 % on `fr3_5d` (beyond 2 standard errors, a tie under the threshold). Coverage rises
  slightly. Err_resim, a mean that a few far-off samples dominate, falls on `fr3_6d` and is mixed on `fr3_5d`.
  cFMPE gains the most, as it starts from the widest tail.
- **What is left.** After DLS, 3.5–4.9 % of the samples (`fr3_6d`) and 2.3–2.9 % (`fr3_5d`) still miss
  1 mm / 1°; 1.6–2.5 % and 1.0–1.4 % miss 10 mm / 5°.
- **Time.** DLS adds 14–15 s per 10⁶ samples to the 297–314 s of drawing them (about 5 %). Clamp adds 0.1 s.
- **Part 3b against Task 1, under each variant** (fine-tune − its checkpoint, paired per pose):
  - Part 3b's loss at 10 mm / 5° shrinks but stays, beyond 2 standard errors on all eight: `fr3_6d` FMPE
    −0.47 to −0.54 points raw, −0.29 to −0.33 after clamp, −0.21 to −0.24 after DLS (cFMPE −0.83, −0.60,
    −0.44); `fr3_5d` FMPE −0.30 to −0.32, −0.16 to −0.17, −0.11 to −0.13 (cFMPE −0.55, −0.29, −0.19).
  - Its gain at 1 mm / 1° (+0.2 to +0.7 points raw and after clamp) turns into a loss after DLS: −0.33 to
    −0.39 points on `fr3_6d` FMPE (cFMPE −0.70) and −0.20 to −0.22 on `fr3_5d` FMPE (cFMPE −0.35), beyond
    2 standard errors on all eight. Once DLS has fixed the typical sample, what is left is the tail, and
    Part 3b's tail is wider.
  - Its gain on Err_post does not change (`fr3_6d` −0.7 to −1.5 × 10⁻³, `fr3_5d` −0.9 to −1.9 × 10⁻⁴,
    under every variant).

**Conclusion for Part 3c.** Both refinements are better than the raw samples. Clamp is free and removes
the joint-limit violations; it gains 2–3 points at 10 mm / 5° and costs a slightly worse pose on the
clamped samples. DLS is the larger step: 10 steps put 95–98 % of the samples within 1 mm / 1°, where the
raw samples reach 8–19 %, and lower Err_post on all 16 checkpoints, for about 5 % more time. Neither
changes the models. A sampler with DLS is a model plus a numerical IK solver, and its metrics score the
pair, so results with and without refinement should not be compared with each other. After refinement,
the Task 1 checkpoints lead the Part 3b fine-tunes on both success rates; Part 3b keeps its lead on
Err_post.

### Part 3d (post hoc): beyond the chosen refinement

**Validation (FMPE seed 0), run on 2026-12-08.** Full tables: `metrics/analysis/fr3_task2_part3d-val.{md,csv}`;
diagnosis in `fr3_task2_part3d_diagnosis_{fr3_6d,fr3_5d}.json`; selection in `fr3_task2_part3d_selection.json`.
The midpoint × 32 raw samples reproduce the Part 1 validation results exactly (difference 0 per pose).
The Part 3c validation files were not rewritten (same sha256 before and after). Differences are variant −
reference (Euler × 64 + DLS 10, λ = 10⁻¹), paired per pose, mean ± standard error.

| task | variant | Err_post | Δ Err_post | success 1 mm/1° | Δ success 1 mm/1° | success 10 mm/5° | s per 10⁶ |
|---|---|---|---|---|---|---|---|
| fr3_6d | Euler + DLS 10 (reference) | 0.01173 | – | 0.9681 | – | 0.9853 | 15 |
| fr3_6d | midpoint × 32 + DLS 10 | 0.01148 | −2.4 ± 0.5 × 10⁻⁴ | 0.9674 | −0.0007 ± 0.0002 | 0.9853 | 18 |
| fr3_6d | Euler + DLS 30 | 0.01157 | −1.6 ± 0.5 × 10⁻⁴ | 0.9738 | +0.0057 ± 0.0005 | 0.9881 | 49 |
| fr3_6d | Euler + LM 10 | 0.01151 | −2.2 ± 1.1 × 10⁻⁴ | 0.9883 | +0.0202 ± 0.0016 | 0.9959 | 18 |
| fr3_6d | Euler + LM 30 | 0.01121 | −5.2 ± 2.5 × 10⁻⁴ | 0.9909 | +0.0228 ± 0.0019 | 0.9962 | 48 |
| fr3_5d | Euler + DLS 10 (reference) | 0.001712 | – | 0.9788 | – | 0.9911 | 15 |
| fr3_5d | midpoint × 32 + DLS 10 | 0.001638 | −7.4 ± 1.2 × 10⁻⁵ | 0.9782 | −0.0006 ± 0.0002 | 0.9913 | 16 |
| fr3_5d | Euler + DLS 30 | 0.001693 | −1.9 ± 0.6 × 10⁻⁵ | 0.9824 | +0.0037 ± 0.0003 | 0.9930 | 43 |
| fr3_5d | Euler + LM 10 | 0.001681 | −3.0 ± 0.8 × 10⁻⁵ | 0.9940 | +0.0152 ± 0.0015 | 0.9975 | 17 |
| fr3_5d | Euler + LM 30 | 0.001636 | −7.5 ± 2.2 × 10⁻⁵ | 0.9958 | +0.0170 ± 0.0018 | 0.9977 | 45 |

- **(a) Midpoint × 32 + DLS does not pass.** Its Err_post is lower by 2.1 % (`fr3_6d`) and 4.3 % (`fr3_5d`),
  beyond 2 standard errors (a tie under the 5 × 10⁻⁴ rule). But its success at 1 mm / 1° is lower by
  0.06–0.07 points, also beyond 2 standard errors, and the rule allows no loss there. The loss is small; the
  rule is applied as written.
- **(b) The remaining misses come from the joint limits.** After DLS 10, 3.2 % (`fr3_6d`) and 2.1 %
  (`fr3_5d`) of the samples miss 1 mm / 1°:
  - 81–82 % of them reach the target if DLS runs without clamping, and all of these end outside the
    limits (all but one on `fr3_5d`). Their raw sample was outside the limits too: 90–92 % of the misses
    started outside, against 1–2 % of the successes. The model put them beyond a limit, near a solution
    that lies beyond it. Clamping moves them onto the limit, and the DLS step cannot leave it.
  - 18–19 % only need more steps: DLS 30 reaches them.
  - Almost none (0.1–0.4 %) is stuck elsewhere. Singularities play no part: the smallest singular value
    of the weighted Jacobian is the same for misses and successes (median 0.43–0.50).
- **(c) LM passes, and beats DLS 30.** On equal iterations, LM 10 raises success at 1 mm / 1° by 2.0
  (`fr3_6d`) and 1.5 points (`fr3_5d`) over DLS 10, at the same cost. LM 30 reaches 0.991 and 0.996 and
  fixes 71 % (`fr3_6d`) and 80 % (`fr3_5d`) of the DLS misses. It loses 2 samples on each task that DLS had
  hit. On the "solution beyond a limit" class it fixes 66 % and 76 %. A likely reading, not separated
  here from the adaptive damping: freezing the joint at its limit lets the other joints move toward a
  solution inside the limits. LM 30 also lowers Err_post by 4.4 % on both tasks (`fr3_6d`: −5.2 × 10⁻⁴,
  just beyond the 5 × 10⁻⁴ threshold). LM 30 is above DLS 30 by 1.7 and 1.3 points of success, beyond 2
  standard errors. DLS 30 passes as well, but adds only 0.6 and 0.4 points.
- **Cost.** LM 30 takes 45–48 s per 10⁶ samples, against 15 s for DLS 10 and about 300 s for the
  sampling (+16 % instead of +5 %). LM 10 takes 17–18 s.

**Selection (rules written before the runs): LM 30 for both tasks; midpoint × 32 + DLS stays out.** Per the
plan, the test (16 models) ran only after a separate go, given on 2026-12-08.

**Test (16 models), run on 2026-12-08 and 2026-12-09.** Full tables:
`metrics/analysis/fr3_task2_part3d-test.{md,csv}`. LM 30 (λ starting at 10⁻¹) refines the raw samples of
each model's Part 3c test result. The quick check finds them identical on all 16: per-pose median position
error differs by 0 and success by less than 10⁻¹⁶. The Part 3c test files were not rewritten (same sha256
before and after).

LM 30 − DLS 10 (the Part 3c refinement), paired per pose. Ranges are over the 8 checkpoints of each task
(4 Task 1, 4 Part 3b). Every difference is beyond 2 standard errors unless the cell says otherwise.

| task | Δ success 1 mm/1° (points) | Δ success 10 mm/5° (points) | Δ Err_post | Δ Err_resim | joint-limit viol. | Δ coverage | s per 10⁶ (DLS 10) |
|---|---|---|---|---|---|---|---|
| fr3_6d | +2.6 to +3.3 | +1.2 to +1.8 | −3.8 to −5.6 × 10⁻⁴ (−2.6 to −4.8 %); within 2 SE on the two cFMPE | −60 to −64 % | 0 → 0 | +0.0008 to +0.0013 | 47–48 (15) |
| fr3_5d | +1.7 to +2.1 | +0.8 to +1.0 | −7.0 to −10.1 × 10⁻⁵ (−4.3 to −5.0 %) | −2 to +8 %, within 2 SE on all 8 | 0 → 0 | +0.0004 to +0.0005 | 44–45 (14) |

FMPE, mean ± standard deviation over the three seeds (cFMPE, one seed, in the full tables):

| task | checkpoint | variant | Err_post | success 1 mm/1° | success 10 mm/5° |
|---|---|---|---|---|---|
| fr3_6d | Task 1 | DLS 10 | 0.01155 ± 0.00014 | 0.9640 ± 0.0005 | 0.9839 ± 0.0003 |
| fr3_6d | Task 1 | LM 30 | 0.01105 ± 0.00014 | 0.9900 ± 0.0001 | 0.9962 ± 0.0000 |
| fr3_6d | Part 3b | DLS 10 | 0.01071 ± 0.00008 | 0.9604 ± 0.0005 | 0.9816 ± 0.0002 |
| fr3_6d | Part 3b | LM 30 | 0.01021 ± 0.00005 | 0.9884 ± 0.0002 | 0.9954 ± 0.0001 |
| fr3_5d | Task 1 | DLS 10 | 0.001623 ± 0.000035 | 0.9768 ± 0.0004 | 0.9901 ± 0.0001 |
| fr3_5d | Task 1 | LM 30 | 0.001552 ± 0.000033 | 0.9944 ± 0.0001 | 0.9977 ± 0.0000 |
| fr3_5d | Part 3b | DLS 10 | 0.001521 ± 0.000021 | 0.9748 ± 0.0004 | 0.9888 ± 0.0001 |
| fr3_5d | Part 3b | LM 30 | 0.001448 ± 0.000019 | 0.9937 ± 0.0001 | 0.9973 ± 0.0001 |

- **LM 30 is better than DLS 10 on all 16, as on validation.** Success at 1 mm / 1° goes from 0.95–0.96 to
  0.984–0.990 (`fr3_6d`) and from 0.97–0.98 to 0.991–0.995 (`fr3_5d`); LM fixes 67–72 % and 71–76 % of the
  samples DLS 10 left. Success at 10 mm / 5° reaches 0.993–0.996 and 0.996–0.998. The validation figures
  carry over: FMPE seed 0 reaches 0.991 and 0.996 on validation, 0.990 and 0.994 on test.
- **Err_post falls further**, by 2.6–4.8 % (`fr3_6d`) and 4.3–5.0 % (`fr3_5d`) below DLS 10. The drop is
  beyond 2 standard errors on 14 of 16; the two `fr3_6d` cFMPE are within (−4.2 and −3.8 ± 2.2 × 10⁻⁴). On
  `fr3_6d` it lies at the 5 × 10⁻⁴ tie threshold, beyond it on four of eight; on `fr3_5d` it is a tie under
  the threshold. Against the raw samples, LM 30 lowers Err_post by 14–16 % (`fr3_6d`) and 7–9 % (`fr3_5d`).
- **The tail of the pose error closes.** After DLS 10 the 95th percentile of the position error was
  0.09–0.36 mm (`fr3_6d`) and 0.02–0.06 mm (`fr3_5d`); after LM 30 it is below 10⁻¹² mm on all 16. Err_resim,
  which the far-off samples dominate, falls by 60–64 % on `fr3_6d` and does not change on `fr3_5d`.
  Joint-limit violations stay at 0, and coverage rises slightly.
- **What is left.** After LM 30, 1.0–1.6 % of the samples (`fr3_6d`) and 0.5–0.9 % (`fr3_5d`) still miss
  1 mm / 1°; 0.4–0.7 % and 0.2–0.4 % miss 10 mm / 5°.
- **Time.** LM 30 takes 47–48 s (`fr3_6d`) and 44–45 s (`fr3_5d`) per 10⁶ samples, three times DLS 10. That
  adds 15–16 % to the 297–314 s of drawing the samples, against 5 % for DLS 10.
- **Part 3b against Task 1** (fine-tune − its checkpoint, paired per pose). Under LM 30, Part 3b's loss in
  success shrinks to less than half but stays beyond 2 standard errors on all eight:
  - at 1 mm / 1°, `fr3_6d` FMPE −0.15 to −0.16 points (cFMPE −0.30), against −0.33 to −0.39 (−0.70) after
    DLS 10; `fr3_5d` FMPE −0.06 to −0.07 (cFMPE −0.13), against −0.20 to −0.22 (−0.35);
  - at 10 mm / 5°, `fr3_6d` FMPE −0.08 (cFMPE −0.15) and `fr3_5d` FMPE −0.04 (cFMPE −0.07).
  
  Its gain on Err_post does not change (`fr3_6d` −0.7 to −1.4 × 10⁻³, `fr3_5d` −0.9 to −2.0 × 10⁻⁴).

**Conclusion for Part 3d.** Midpoint × 32 + DLS fails its rule: its Err_post gain costs a small loss in
success. Most samples DLS misses were drawn beyond a joint limit, near a solution that lies beyond it.
Limit-aware LM with 30 iterations, chosen on validation, is better than DLS 10 on all 16 test checkpoints:
98.4–99.5 % of the samples within 1 mm / 1°, Err_post a further 3–5 % lower, no joint-limit violations. It
costs three times as much as DLS 10, 15–16 % of the sampling time. Like Part 3c, this is post-processing:
its metrics score the model together with the solver, and adoption is left open. Under LM 30 the Task 1
checkpoints still lead the Part 3b fine-tunes on both success rates, by less than half the margin they had
after DLS 10. Part 3b keeps its lead on Err_post.

## Summary

| criterion | question | result | benchmark setting |
|---|---|---|---|
| 1 | midpoint × 32 vs Euler × 64 | midpoint: Err_post about 1–4 % lower (a tie under 5 × 10⁻⁴), pose clearly worse, same time | Euler × 64 |
| 2 | Gaussian tails | tails cause no divergence in normal runs; truncation changes nothing that matters; shrinking x(0) trades the posterior for per-sample accuracy | scale 1.0, no truncation |
| 3 | a few more optimisation steps, own data | no gain on Err_post, slightly worse pose | Task 1 checkpoints |
| 3b (post hoc) | the same, on new data | Err_post 5–8 % lower on all 8 test checkpoints, typical sample closer; wider tail (Err_resim, success at 10 mm / 5°, joint limits) | open: a decision for the benchmark |
| 3c (post hoc) | refine the samples: clamp to the joint limits; 10 DLS steps | clamp: no joint-limit violations, success at 10 mm / 5° +1.8–2.7 points, Err_post unchanged; DLS: success at 1 mm / 1° from 0.08–0.19 to 0.95–0.98, Err_post 11–13 % (`fr3_6d`) and 3–4 % (`fr3_5d`) lower on all 16, about 5 % more time | open: post-processing, reported apart from the raw samples |
| 3d (post hoc) | beyond DLS 10: midpoint + DLS; why samples miss; limit-aware LM | midpoint + DLS fails (success 0.06–0.07 points lower on validation); most DLS misses sit at a joint limit near a solution beyond it; LM 30 on all 16: success at 1 mm / 1° 0.984–0.995 (+1.7 to +3.3 points over DLS 10), Err_post a further 3–5 % lower (within 2 SE on the two `fr3_6d` cFMPE), 15–16 % more time than the sampling alone | open: post-processing, as 3c |

Criteria 1–3 do not change the benchmark's setting. Part 3b is the only change in Task 2 that improves
the models themselves on the primary metric. It shows that the 3M models are limited by their fixed
training set. Part 3c leaves the models unchanged and refines their samples: ten DLS steps put almost every
sample on its target and lower Err_post on all 16 checkpoints. Part 3d's limit-aware LM goes further: with
30 iterations, 98–99.5 % of the samples land within 1 mm / 1°, and Err_post falls a little more. Whether to adopt the fine-tuned checkpoints,
to train with new data from the start, or to report refined samples next to the raw ones is left to the
benchmark owners.
