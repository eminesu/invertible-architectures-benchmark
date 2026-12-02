# FR3: cosine vs constant learning rate (FMPE α = 1, 3M, `fr3_6d`, 50 epochs)

**Answer: cosine is better.** On validation, the constant learning rate gives a 73% higher Err_post
(0.0356 vs 0.0206) and a 4.3× higher median position error (19.2 mm vs 4.47 mm). The evaluation-seed
noise is 2.1% and 0.22%.

Scope: one model (FMPE α = 1, 3M parameters), one task (`fr3_6d`), one training seed (0), 50 epochs,
validation split only (200 poses). This is a protocol check, so nothing here is selected for reporting and
nothing was evaluated on test. Do not generalise it to other models, tasks or lengths. Branch
`emine-fr3-fmpe-lr-schedule-test`, made from the Part A branch `emine-fr3-shared-ground-truth-convergence-seeds`.
It uses the verified shared ground truth: `scripts/install_fr3_ground_truth.sh` checked all four hashes, and
every result below carries `gt_sha256` 28a1c3cb… (fr3_6d val).

## Setup

- **Code change.** `experiments/train_fmpe.py` gets `--schedule {cosine,constant}`, with `cosine` as the
  default. `cosine` is the old code path unchanged (`CosineAnnealingLR`, `T_max = epochs × steps per epoch`).
  `constant` builds no scheduler, so the lr stays at `--lr` (1e-3) for every step. `schedule` is written to
  `config.json` through `vars(args)`.
- **Check that the default path is unchanged.** A command without `--schedule` builds the same scheduler as
  before. I replayed the default path for 50 × 1000 steps on a dummy parameter. Its end-of-epoch lr equals
  the `lr` column of the committed `experiments/runs/fr3_6d_fmpe_s0/log.csv` exactly, with a maximum
  absolute difference of 0.0. The constant path gives 1e-3 at every epoch. No full retrain was done.
- **The constant run vs the committed run.** `experiments/runs/fr3_6d_fmpe_constlr_s0/config.json` differs
  from `fr3_6d_fmpe_s0/config.json` only in `schedule: constant` and `run_name`. The scheduler draws no
  random numbers, so the initialisation, the training and validation data (seeds 10000 and 20000) and the
  batch order are the same. The first epochs agree to the fourth decimal: epoch 1 train loss 7.4636 vs 7.4635.
- **Evaluation.** Euler × 64 with `--redraw-nonfinite` on `split='val'` (200 poses × 1000 samples, GT
  n = 1000). All commands are in `experiments/run_fr3_fmpe_lr_schedule_test.sh`. The table and figure come
  from `experiments/fr3_fmpe_lr_schedule_test.py`.
- **Reproduction.** The cosine model at eval seed 0 (`fr3_6d_fmpe_s0_schedtest`) reproduces the committed
  `fr3_6d_fr3_6d_fmpe_s0_eulerx64_val.json` bit for bit: Err_post mean 0.0205979, median position error
  4.47107 mm, success 0.01736 / 0.83593.
- **Model file.** `model.pt` of the constant run is not committed. It is kept locally at
  `experiments/runs/fr3_6d_fmpe_constlr_s0/model.pt`.

## Results (validation, 200 poses)

Relative change is constant vs cosine at eval seed 0. The noise row is |seed 1 − seed 0| of the cosine
model. The noise row's relative change is that noise divided by the seed 0 value.

| | train time | final train / val loss | best epoch | Err_post mean | Err_post median | Err_resim mean | pos err median / p95 (mm) | rot err median / p95 (°) | success 1 mm / 1° | success 10 mm / 5° | joint-limit violation | coverage (median) | redrawn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cosine (committed), eval seed 0 | 970 s ¹ | 3.319 / 3.341 | 50 | 0.02060 | 0.00935 | 0.00297 | 4.471 / 13.71 | 1.080 / 3.639 | 0.01736 | 0.8359 | 0.0749 | 0.984 | 0 |
| cosine (committed), eval seed 1 | – | – | – | 0.02104 | 0.01015 | 0.00315 | 4.461 / 13.68 | 1.080 / 3.640 | 0.01760 | 0.8354 | 0.0771 | 0.985 | 0 |
| constant | 438 s ² | 3.758 / 3.756 | 48 | 0.03559 | 0.02257 | 0.02619 | 19.16 / 52.94 | 4.742 / 12.02 | 0.00001 | 0.1159 | 0.0964 | 0.775 | 0 |
| relative change, constant vs cosine | – | +13.2% / +12.4% | – | **+72.8%** | +141% | +782% | **+329%** / +286% | +339% / +230% | −99.9% | −86.1% | +28.6% | −21.3% | – |
| eval-seed noise (cosine), relative | – | – | – | 2.1% | 8.6% | 6.2% | 0.22% / 0.24% | 0.02% / 0.02% | 1.4% | 0.07% | 2.9% | 0.10% | – |

¹ Taken from the committed `summary.json`. It is not known whether that run had the GPU to itself. Its
first epoch took 20 s against 9 s for the constant run, so the two times are not comparable, and the
scheduler step costs far less than this difference.
² RTX 3060 Laptop. The GPU was not shared: no other compute process was running when the queue started,
and the jobs ran one at a time. This time covers the 50 training epochs plus the provisional
re-simulation in `train_fmpe.py`.

Both main metrics are far beyond the Part B thresholds (Err_post ≥ 5%, median position error ≥ 10%) and
far beyond the evaluation-seed noise, and they point the same way, so this is not mixed. Every other column
agrees. The constant run's best epoch is 48 rather than 50 because its validation loss still fluctuates at
lr 1e-3 (figure, panel a). The table is in `metrics/analysis/fr3_fmpe_lr_schedule_test.csv`.

## Figure

![cosine vs constant learning rate](../../experiments/figures/fmpe/learning_curves/lr_schedule_test_fmpe_fr3_6d.png)

*How to read it: all three panels share the epoch axis (log scale). Blue solid is the committed cosine run
and orange dashed is the constant run. (a) Validation flow-matching loss, i.e. the velocity regression error
on the 20,000 held-out samples, with log-log axes. (b) Mean training loss per epoch, with log-log axes and
the same y range as (a). (c) Learning rate at the end of each epoch, on a linear axis. Lower is better in
(a) and (b).* The figure is saved as `experiments/figures/fmpe/learning_curves/lr_schedule_test_fmpe_fr3_6d.{png,svg}`.

The curves lie on top of each other while the cosine lr is still close to 1e-3. They separate from about
epoch 10, which is when the cosine lr starts to fall. By epoch 50 the cosine run is 11% lower in validation
loss and 12% lower in training loss. The constant run's curves flatten instead and stay noisy.

## What it means for Part B

For this model, much of the 50-epoch result comes from the cosine decay at the end of training. Part B's
doubling runs therefore compare lengths whose decay phase also lengthens, so a gain from a longer run
mixes "more steps" with "a longer annealing tail". Whether that matters for the Part B design is your
decision.

## Files

- `experiments/train_fmpe.py`: adds the `--schedule` option.
- `experiments/run_fr3_fmpe_lr_schedule_test.sh`: the GPU queue.
- `experiments/fr3_fmpe_lr_schedule_test.py`: builds the table and the figure.
- `experiments/runs/fr3_6d_fmpe_constlr_s0/`: `config.json`, `log.csv`, `summary.json`. `model.pt` is local only.
- `metrics/results/fr3_6d_fr3_6d_fmpe_s0_schedtest{,_evalseed1}_eulerx64_val.{json,npz}`.
- `metrics/results/fr3_6d_fr3_6d_fmpe_constlr_s0_eulerx64_val.{json,npz}`.
- `metrics/analysis/fr3_fmpe_lr_schedule_test.csv`.
- `experiments/figures/fmpe/learning_curves/lr_schedule_test_fmpe_fr3_6d.{png,svg}`.
