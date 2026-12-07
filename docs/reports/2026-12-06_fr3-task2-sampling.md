# FR3 Task 2: sampling and post-training optimisation

**Status: draft, all three parts run (2026-12-07).** The decision rules below were written on 2026-12-06,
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
```

All result names carry `_t2`, for example `fr3_6d_fr3_6d_fmpe_e300_s0_t2_midpointx32_ls0.5_val.json`, so
no Task 1 result is overwritten. Fine-tuned runs are written to `experiments/runs/<run>_ft<E>e_lr<lr>/`.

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
  not touched, and the script refuses to overwrite a finished fine-tuned run.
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
  by 1.5 to 2.2 times, and joint-limit violations fall by 4.5 to 7 times. The seed spread is far smaller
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

Not tested: fine-tuning on new training data. All checkpoints saw the same 10⁶ training samples 300
times. Their final training loss is below their validation loss (by 0.058 on `fr3_6d` and 0.029 on
`fr3_5d`, FMPE seed 0). On `fr3_6d` the gap was near 0 at epoch 50. Task 1 Part D found that this gap grows with
model size, so the models may be partly memorising their training data.

## Summary

| criterion | question | result | benchmark setting |
|---|---|---|---|
| 1 | midpoint × 32 vs Euler × 64 | midpoint: Err_post about 1–4 % lower (a tie under 5 × 10⁻⁴), pose clearly worse, same time | Euler × 64 |
| 2 | Gaussian tails | tails cause no divergence in normal runs; truncation changes nothing that matters; shrinking x(0) trades the posterior for per-sample accuracy | scale 1.0, no truncation |
| 3 | a few more optimisation steps | no gain on Err_post, slightly worse pose | Task 1 checkpoints |

None of the three changes the benchmark's setting. The Task 1 numbers remain the reference.
