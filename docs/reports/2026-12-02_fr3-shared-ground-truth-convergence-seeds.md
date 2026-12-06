# FR3: shared ground truth, training length and seeds

Models in scope, both tasks (`fr3_6d`, `fr3_5d`), all sampled with Euler × 64: FMPE α = 1 3M (headline,
`fr3_<task>_fmpe_s0`), FMPE α = 0 3M (`fr3_<task>_fmpe_a0_s0`), FMPE α = 1 1M
(`fr3_<task>_fmpe_p1000000_s0`) and cFMPE at its nominal prior (`fr3_<task>_cfmpe_s0`).

Every evaluation in this report ran on one laptop: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB), PyTorch
2.14.1+cu126, Windows 11. GPU jobs ran one after another.

## Part A: one shared ground truth

**Answer.** The six FMPE results are **confirmed**: re-scored on the verified ground truth they reproduce
the committed numbers exactly. cFMPE on `fr3_5d` is **confirmed**. cFMPE on `fr3_6d` is **changed** by
the rule of this task, on one metric only: its Err_post is a tie (+6.7e-5), but its median position error
moved by +0.26% (5.932 → 5.947 mm), above the sampling-noise threshold of 0.19% (defined below). That
metric does not depend on the ground truth, so the shift comes from different samples (same seed, other
GPU), not from the ground truth. No ranking changed. Both values are kept and nothing was replaced. The
verified ground truth is now in the repository (`metrics/ground_truth/fr3/`), with an install script.

**Files added or changed in Part A**

- `metrics/ground_truth/fr3/`: the four verified ground-truth files (byte copies, same names) and a
  `README.md` with their hashes.
- `scripts/install_fr3_ground_truth.sh`: copies them into `metrics/cache/` and checks every sha256. It
  never overwrites a cache file with another hash; it stops and says so. Tested with an empty cache, with
  the files already installed, and with a conflicting file of the same name.
- `metrics/evaluate.py`: every result json now has `gt_sha256`, the sha256 of the ground-truth cache file
  the evaluation read (same path logic as `metrics.ground_truth.ground_truth_posterior`), next to `split`.
  Nothing else changed. Check: the toy prior baseline (`kinematics`, 1000 poses) gives exactly the
  committed numbers (Err_post 0.241646, Err_resim 2.731344) and records the hash of the kinematics cache;
  the FR3 oracle on `fr3_6d` val records `28a1c3cb…`, the verified val file.
- `experiments/run_fr3_gtcheck.sh`: the eight `_gtcheck` re-scores, one at a time.
- `experiments/fr3_shared_gt_part_a.py`: builds tables 1–6 and their CSVs from the files.

### 1. Ground-truth files

| File | Set | Size (bytes) | Expected sha256 | Local sha256 | Match |
|---|---|---|---|---|---|
| `gt_fr3_6d_n1000_s777_3297457ebd.npz` | `fr3_6d` val | 11,227,802 | `28a1c3cb09ac0a98cae41165ac7a991bba47eb861bd69ce3c205756b9dcefe3b` | `28a1c3cb09ac0a98cae41165ac7a991bba47eb861bd69ce3c205756b9dcefe3b` | yes |
| `gt_fr3_6d_n1000_s777_fb7720ec0b.npz` | `fr3_6d` test | 56,125,402 | `711109df632d22444df9f80fbe87ac994d71687e44c6b6796eddaa4777c01063` | `711109df632d22444df9f80fbe87ac994d71687e44c6b6796eddaa4777c01063` | yes |
| `gt_fr3_5d_n1000_s777_068e186e5c.npz` | `fr3_5d` val | 11,223,002 | `90a6fa733143b6a1d8da5679857a327beca5bf08ccf8d80f7751bd0fc384182a` | `90a6fa733143b6a1d8da5679857a327beca5bf08ccf8d80f7751bd0fc384182a` | yes |
| `gt_fr3_5d_n1000_s777_f0b43cd65f.npz` | `fr3_5d` test | 56,101,402 | `bf60146d296ef6541c2f33224b26f9c6bcebe5604c4e62ef4b207fa99b80ecc8` | `bf60146d296ef6541c2f33224b26f9c6bcebe5604c4e62ef4b207fa99b80ecc8` | yes |

The two test files are above 50 MB; after asking, they were committed as they are (no compression, no
LFS). The copies in `metrics/ground_truth/fr3/` have the same hashes.

**How the team uses it.** Run `bash scripts/install_fr3_ground_truth.sh` once before scoring anything on
FR3, and never let an evaluation generate its own set. The cache file name depends only on the task, the
poses, `n_gt` and the seed, not on the contents. A locally generated set therefore gets the same name but
other contents, so it is silently used instead. This is what happened with the cFMPE caches (its report
lists other hashes for the same four names). The install script catches such a file. From now on
`gt_sha256` in each result json shows which file was used.

### 2. Pose files

| File | Set | Poses | sha256 |
|---|---|---|---|
| `metrics/conditions/fr3_6d_val.npz` | `fr3_6d` val | 200 | `04b935c2cf2b4de1e0f1bd31c2f2dbb93b9d3e766f90ec9391c621de277bbc29` |
| `metrics/conditions/fr3_6d.npz` | `fr3_6d` test | 1000 | `9395dba83474953a633aab2cecce39ecf47e34738f30247965910de41b7dabc4` |
| `metrics/conditions/fr3_5d_val.npz` | `fr3_5d` val | 200 | `bd1041978aed1256b9b0f33679463dee268963da741f917c7eaa0a42bea2f973` |
| `metrics/conditions/fr3_5d.npz` | `fr3_5d` test | 1000 | `fe16db5884967db603ab892f1497eee72407fcfbb2c1fc7a7eba2714ec5b8cd8` |

Both evaluation scripts used here (`evaluate_fmpe.py`, `evaluate_conditional_fmpe.py`) build no poses:
they call `metrics.evaluate.evaluate`, which loads the poses with `load_test_conditions`.

### 3–4. Re-score on the verified ground truth

Commands (`experiments/run_fr3_gtcheck.sh`), test split, 1000 poses × 1000 samples, evaluation seed 0:

- FMPE: `evaluate_fmpe.py <run> --solver euler:64 --device cuda --seed 0 --redraw-nonfinite --name <run>_gtcheck`
- cFMPE: `evaluate_conditional_fmpe.py <run> --split test --device cuda --threads 4 --seed 0 --solver euler:64 --chunk 8192 --redraw-nonfinite --name <run>_gtcheck`
  (the settings recorded in its committed result: nominal prior, Euler × 64, seed 0, redraw on).

Results: `metrics/results/<task>_<run>_gtcheck_eulerx64.json` (FMPE) and
`<task>_<run>_gtcheck_width1-1-1-1-1-1-1_eulerx64.json` (cFMPE). Every one records the verified test hash
in `gt_sha256`.

**Verdict rule.** Confirmed = |ΔErr_post mean| < 5e-4, and every pose metric within sampling noise.
Sampling noise comes from the only committed repeat with another evaluation seed. That repeat is
`fr3_6d` FMPE α = 1 and α = 0, evaluation seeds 0 and 1, same model and ground truth. The threshold is
twice the larger of the two seed differences:

| Pose metric | Seed 0 vs 1 (α = 1, α = 0) | Threshold |
|---|---|---|
| median position error (relative) | 0.051%, 0.096% | 0.19% |
| success at 1 mm / 1° | 1.9e-4, 6.7e-5 | 3.8e-4 |
| success at 10 mm / 5° | 3.4e-4, 7.9e-4 | 1.6e-3 |

Two seed pairs are a small sample, so this threshold is rough.

#### `fr3_6d` (test)

| Model | Sampler | Err_post mean: committed / gtcheck / Δ | Err_post median: c / g / Δ | Err_resim mean: c / g / Δ | Median pos. error (mm): c / g / Δ | Success 1 mm, 1°: c / g / Δ | Success 10 mm, 5°: c / g / Δ | Redrawn (c / g) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| FMPE α = 1, 3M | Euler × 64 | 0.02207 / 0.02207 / 0 | 0.00989 / 0.00989 / 0 | 0.00493 / 0.00493 / 0 | 4.571 / 4.571 / 0 | 0.01701 / 0.01701 / 0 | 0.8221 / 0.8221 / 0 | 1 / 1 | confirmed |
| FMPE α = 0, 3M | Euler × 64 | 0.02378 / 0.02378 / 0 | 0.01118 / 0.01118 / 0 | 0.00936 / 0.00936 / 0 | 7.361 / 7.361 / 0 | 0.00295 / 0.00295 / 0 | 0.6293 / 0.6293 / 0 | 0 / 0 | confirmed |
| FMPE α = 1, 1M | Euler × 64 | 0.02811 / 0.02811 / 0 | 0.01461 / 0.01461 / 0 | 0.01544 / 0.01544 / 0 | 6.943 / 6.943 / 0 | 0.00426 / 0.00426 / 0 | 0.6405 / 0.6405 / 0 | 0 / 0 | confirmed |
| cFMPE | Euler × 64, nominal prior | 0.02741 / 0.02748 / +6.7e-5 | 0.01456 / 0.01465 / +9.1e-5 | 0.00698 / 0.00695 / −2.7e-5 | 5.932 / 5.947 / +0.015 (+0.26%) | 0.01427 / 0.01420 / −7.0e-5 | 0.6993 / 0.6979 / −1.3e-3 | 0 / 0 | **changed** (median pos. error only) |

#### `fr3_5d` (test)

| Model | Sampler | Err_post mean: committed / gtcheck / Δ | Err_post median: c / g / Δ | Err_resim mean: c / g / Δ | Median pos. error (mm): c / g / Δ | Success 1 mm, 1°: c / g / Δ | Success 10 mm, 5°: c / g / Δ | Redrawn (c / g) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| FMPE α = 1, 3M | Euler × 64 | 0.003194 / 0.003194 / 0 | 0.001257 / 0.001257 / 0 | 0.000514 / 0.000514 / 0 | 3.297 / 3.297 / 0 | 0.05057 / 0.05057 / 0 | 0.9021 / 0.9021 / 0 | 0 / 0 | confirmed |
| FMPE α = 0, 3M | Euler × 64 | 0.003250 / 0.003250 / 0 | 0.001351 / 0.001351 / 0 | 0.001035 / 0.001035 / 0 | 4.903 / 4.903 / 0 | 0.01783 / 0.01783 / 0 | 0.8114 / 0.8114 / 0 | 0 / 0 | confirmed |
| FMPE α = 1, 1M | Euler × 64 | 0.004136 / 0.004136 / 0 | 0.001923 / 0.001923 / 0 | 0.001275 / 0.001275 / 0 | 4.488 / 4.488 / 0 | 0.02410 / 0.02410 / 0 | 0.8212 / 0.8212 / 0 | 0 / 0 | confirmed |
| cFMPE | Euler × 64, nominal prior | 0.003846 / 0.003885 / +3.9e-5 | 0.001809 / 0.001725 / −8.4e-5 | 0.001213 / 0.001214 / +1.1e-6 | 4.032 / 4.039 / +0.007 (+0.17%) | 0.04103 / 0.04067 / −3.6e-4 | 0.8354 / 0.8353 / −1.1e-4 | 0 / 0 | confirmed |

The six FMPE rows reproduce the committed results exactly, as they should: same laptop, same seed, and
the same ground-truth files they were first scored on. The only diverged sample is again the one known
`fr3_6d` α = 1 sample, redrawn once.

cFMPE was first scored on locally regenerated ground truth on a GTX 1650 Ti (its report). On the verified
ground truth its Err_post moves by +6.7e-5 (`fr3_6d`) and +3.9e-5 (`fr3_5d`), well inside the 5e-4 noise
of the oracle. The median position error and the success rates are computed from the model samples and
the poses alone, not from the ground truth. Their small shifts come from drawing the samples on another
GPU with the same seed. On `fr3_6d` one of them, the median position error (+0.26%), is just above the
0.19% threshold, so the rule marks the row as changed. Coverage, which does use the ground truth, moves by
2e-5 (`fr3_6d`) and −1.8e-4 (`fr3_5d`).

**Ranking.** Unchanged on both tasks. By test Err_post: `fr3_6d` FMPE α = 1 3M 0.0221 < FMPE α = 0 0.0238
< cFMPE 0.0275 < FMPE 1M 0.0281. cFMPE vs 1M is 6.3e-4 apart (committed: 7.0e-4), just above the tie
line. `fr3_5d`: 0.00319 < 0.00325 (a tie) < cFMPE 0.00388 < 1M 0.00414.

cFMPE sampling took 111 s (`fr3_6d`) and 107 s (`fr3_5d`) for 10⁶ samples on the RTX 3060 Laptop,
against 310 s and 298 s in its committed results on the GTX 1650 Ti. FMPE 3M took 100 s and FMPE 1M
49–51 s. These are RTX 3060 Laptop times with the GPU not shared. During the first FMPE evaluation the CPU
also ran the hashing for tables 1–2.

### 5. Training data

| Model | Run | `n_train` | `n_val` | Model seed | Train / val data seed | Notes |
|---|---|---|---|---|---|---|
| FMPE α = 1, 3M | `fr3_6d_fmpe_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | seeds not in `config.json`; from `train_fmpe.py` (10000 / 20000 + seed) |
| FMPE α = 0, 3M | `fr3_6d_fmpe_a0_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | same; α = 0 |
| FMPE α = 1, 1M | `fr3_6d_fmpe_p1000000_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | same; 993,723 parameters (hidden 284) |
| cFMPE | `fr3_6d_cfmpe_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | `data_seeds` in `config.json`; width-conditioned prior family, widths in [0.5, 1], nominal fraction 0.25 (audited 25.07% nominal rows); trained on a GTX 1650 Ti |
| FMPE α = 1, 3M | `fr3_5d_fmpe_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | as `fr3_6d` |
| FMPE α = 0, 3M | `fr3_5d_fmpe_a0_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | as `fr3_6d`; α = 0 |
| FMPE α = 1, 1M | `fr3_5d_fmpe_p1000000_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | 999,787 parameters (hidden 285) |
| cFMPE | `fr3_5d_cfmpe_s0` | 1,000,000 | 20,000 | 0 | 10000 / 20000 | as `fr3_6d` cFMPE |

All eight runs use the same sizes and seeds, batch 1000, Adam lr 1e-3 with weight decay 1e-5, cosine
schedule, grad clip 10, 50 epochs. The only data difference is cFMPE's prior family: with the same seeds
its joints are drawn from contracted intervals, and only 25.07% of its rows come from the nominal prior.
The FMPE configs do not record the data seeds or a data hash. Part C adds both.

### 6. Training-length evidence (committed files only)

| Model | Task | Val log-log slope, epochs 30–50 | Share of total improvement in the last 10 epochs | Val loss epoch 25 / 40 / 50 |
|---|---|---|---|---|
| FMPE α = 1, 3M | `fr3_6d` | −0.158 | 2.76% | 3.716 / 3.404 / 3.341 |
| FMPE α = 0, 3M | `fr3_6d` | −0.083 | 2.42% | 4.771 / 4.536 / 4.491 |
| FMPE α = 1, 1M | `fr3_6d` | −0.134 | 1.97% | 3.815 / 3.529 / 3.473 |
| cFMPE | `fr3_6d` | −0.221 | 3.40% | 2.934 / 2.595 / 2.522 |
| FMPE α = 1, 3M | `fr3_5d` | −0.088 | 3.63% | 4.871 / 4.672 / 4.613 |
| FMPE α = 0, 3M | `fr3_5d` | −0.053 | 2.66% | 5.856 / 5.662 / 5.626 |
| FMPE α = 1, 1M | `fr3_5d` | −0.076 | 2.17% | 4.939 / 4.729 / 4.684 |
| cFMPE | `fr3_5d` | −0.110 | 3.72% | 4.223 / 3.963 / 3.904 |

Slopes and shares are from `metrics/analysis/fr3_loglog.csv` (share = (L(40) − L(50)) / (L(1) − L(50))).
The losses are from each run's `log.csv`, epochs counted from 1. In all eight runs the lowest validation
loss is at the last epoch and the curve is still falling. cFMPE falls fastest, then FMPE α = 1 3M, then
1M, then α = 0. The losses of different α and of cFMPE average over different distributions, so only
slopes are compared across models. The cosine schedule brings the learning rate to zero at epoch 50 and
flattens the end of every curve. These numbers therefore make the runs look closer to convergence than
they are. They suggest that all four models would gain from longer training, cFMPE and FMPE α = 1 3M
most, FMPE α = 0 least. Only separate longer runs (Part B) can show how much.

CSV: `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_table{1..6}_*.csv`.

## Part B, stage 1: FMPE α = 1 3M, fr3_6d

Stage 2 (FMPE α = 0 3M, FMPE α = 1 1M and cFMPE, and the fr3_5d task) is in the section "Part B,
stage 2: other models" below. This section covers only the headline model on fr3_6d.

**Answer: the chosen length is 300 epochs, and it may still not be converged.** Every step tried was a
clear gain on validation: 75 over 50, 100 over 75, 150 over 100, 200 over 150 and 300 over 200. Per your
instruction, nothing longer than 300 was trained.

No length shows overfitting. Each run's lowest validation loss is at its last epoch, and each longer run is
better than every shorter one. The gap between validation and training loss does widen with length: 0.022
at 50 epochs, 0.044 at 100, 0.051 at 200 and 0.058 at 300.

Earlier versions of this section chose 100 and then 200 epochs, before the longer runs existed.

**How convergence is judged.** Part B keeps the cosine schedule, which the schedule test
(`docs/reports/2026-12-02_fr3-fmpe-lr-schedule-test.md`) found clearly better than a constant learning rate
for this model. Each length gets its own full cosine schedule, so the question answered is the training
length under cosine. Cosine brings the learning rate to zero at the last epoch, so every curve flattens at
its end whether or not the run has converged. For that reason convergence is judged only by comparing
separate runs of different lengths, each trained from scratch: a shorter run counts as converged when the
longer one is not better on validation beyond noise.

The rule uses validation only (200 poses, Euler × 64, eval seed 0):
- **Beyond noise:** Err_post (mean) or the median position error is lower by more than the B1 noise.
- **Clear gain:** Err_post drops by ≥ 5% or the median position error drops by ≥ 10%, and neither gets
  worse by that amount.
- **Mixed:** one metric improves while the other gets worse beyond its threshold.

The log-log slopes below are support only. Each slope is the relative speed of a curve under its own
schedule, not a measure of convergence.

**Setup.**
- The new runs are `fr3_6d_fmpe_e{75,100,150,200,300}_s0`, trained by `experiments/run_fr3_partb.sh` with the
  default cosine schedule.
- Each run's `config.json` differs from `experiments/runs/fr3_6d_fmpe_s0/config.json` only in `epochs` and
  `run_name`. The data seeds (10000 / 20000) and the initialisation are the same, so the first epochs
  coincide (figure B1).
- `nvidia-smi` showed no other compute process before each training run.
- `scripts/install_fr3_ground_truth.sh` verified all four hashes first.
- Every new result JSON carries the verified `gt_sha256`: val `28a1c3cb…`, test `711109df…`.
- The tables and figures come from `experiments/fr3_shared_gt_part_b.py`.

### Table 7: validation noise of the 50-epoch run (B1)

Seed 0 (`fr3_6d_fmpe_s0_partb`) reproduces the committed `fr3_6d_fr3_6d_fmpe_s0_eulerx64_val.json` bit for
bit: Err_post 0.0205979 and median position error 4.47107 mm. The noise is far below the 5% / 10% stop
limits.

| | Err_post mean | Err_post median | Err_resim mean | pos err median / p95 (mm) | rot err median / p95 (°) | success 1 mm / 1° | success 10 mm / 5° | joint-limit violation | coverage (median) | redrawn |
|---|---|---|---|---|---|---|---|---|---|---|
| eval seed 0 | 0.020598 | 0.009346 | 0.002968 | 4.4711 / 13.711 | 1.0797 / 3.6390 | 0.01736 | 0.83593 | 0.07491 | 0.984 | 0 |
| eval seed 1 | 0.021038 | 0.010152 | 0.003152 | 4.4612 / 13.679 | 1.0795 / 3.6397 | 0.01760 | 0.83536 | 0.07711 | 0.985 | 0 |
| \|difference\| (B1 noise) | 0.000440 | 0.000806 | 0.000184 | 0.0098 / 0.033 | 0.0002 / 0.0006 | 0.00024 | 0.00058 | 0.0022 | 0.001 | – |
| relative | **2.1%** | 8.6% | 6.2% | **0.22%** / 0.24% | 0.02% / 0.02% | 1.4% | 0.07% | 2.9% | 0.10% | – |

### Table 8: every length tried, validation (200 poses)

| epochs | train time | final train / val loss | gap (val − train) | epoch of lowest val loss | val-loss slope, last 40% (log-log) | Err_post mean / median | Err_resim mean | pos err median / p95 (mm) | rot err median / p95 (°) | success 1 mm / 1° | success 10 mm / 5° | joint-limit violation | coverage | redrawn samples | Err_post vs previous | pos err median vs previous | verdict | overfitting |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 (committed) | 970 s ¹ | 3.319 / 3.341 | 0.022 | 50 | −0.158 (30–50) | 0.02060 / 0.00935 | 0.00297 | 4.471 / 13.71 | 1.080 / 3.639 | 0.0174 | 0.8359 | 0.0749 | 0.984 | 0 | – | – | – | none |
| 75 | 695 s | 3.265 / 3.297 | 0.032 | 75 | −0.148 (45–75) | 0.01811 / 0.00758 | 0.00226 | 3.744 / 11.07 | 0.898 / 2.977 | 0.0295 | 0.8831 | 0.0664 | 0.988 | 1 | **−12.1%** | **−16.3%** | clear gain (vs 50) | none |
| 100 | 893 s | 3.231 / 3.275 | 0.044 | 100 | −0.140 (60–100) | 0.01662 / 0.00666 | 0.00154 | 3.353 / 9.675 | 0.804 / 2.597 | 0.0422 | 0.9063 | 0.0605 | 0.990 | 1 | **−8.2%** | **−10.4%** | clear gain (vs 75) | none |
| 150 | 1286 s | 3.193 / 3.240 | 0.047 | 150 | −0.135 (90–150) | 0.01475 / 0.00572 | 0.00139 | 2.924 / 8.164 | 0.695 / 2.142 | 0.0573 | 0.9274 | 0.0527 | 0.992 | 1 | **−11.2%** | **−12.8%** | clear gain (vs 100) | none |
| 200 | 1741 s | 3.170 / 3.221 | 0.051 | 200 | −0.129 (120–200) | 0.01381 / 0.00513 | 0.00087 | 2.691 / 7.510 | 0.630 / 1.915 | 0.0736 | 0.9366 | 0.0492 | 0.993 | 0 | **−6.4%** | −8.0% | clear gain (vs 150) | none |
| 300 | 2613 s | 3.144 / 3.201 | 0.058 | 300 | −0.121 (180–300) | 0.01282 / 0.00497 | 0.00068 | 2.326 / 6.584 | 0.545 / 1.691 | 0.1061 | 0.9468 | 0.0435 | 0.992 | 0 | **−7.1%** | **−13.6%** | clear gain (vs 200) | none |
| 100 vs 50 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | −19.3% | −25.0% | clear gain | – |
| 200 vs 100 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | −17.0% | −19.8% | clear gain | – |
| 300 vs 50 | – | – | – | – | – | – | – | – | – | – | – | – | – | – | −37.7% | −48.0% | clear gain | – |

- **Train times.** The times for 75 to 300 epochs are RTX 3060 Laptop times with the GPU not shared: no
  other compute process was running and the jobs ran one at a time. They include the provisional
  re-simulation at the end of `train_fmpe.py`, and come to about 8.6–9.3 s per epoch.
- ¹ The 50-epoch time comes from the committed `summary.json`. It is not known whether that run had the
  GPU to itself, and its first epoch took 20 s against about 9 s here, so its time is not comparable.
- **Overfitting check.** A run is flagged when its lowest validation loss is not at its last epoch, or when
  it is worse on validation (Err_post, median position error or final val loss) than any shorter run.
  No length is flagged. Every run reaches its lowest validation loss at its last epoch, and every longer
  run beats every shorter one. The losses are comparable because all runs share the model and the
  objective. The gap between validation and training loss widens with length, from 0.022 at 50 epochs to
  0.044 at 100, 0.051 at 200 and 0.058 at 300, so the model fits the training data increasingly more closely than the
  held-out data. The validation loss still falls at every length, so this is not overfitting yet.
- **Every metric improves at every step, with one exception.** The median coverage dips by 0.001 from
  200 to 300 epochs (0.993 → 0.992), which is exactly its B1 noise.
- **The 200 vs 150 step.** Only Err_post clears its bar here (−6.4% against 5%). The median position error
  falls 8.0%, which is below 10% but far beyond its noise.
- **The 300 vs 200 step**, checked in the order you set:
  1. *Problems:* none. Train and val losses are finite at every epoch. The largest rise between
     consecutive epochs is +0.020 in train loss and +0.043 in val loss (at epoch 35), much like the 200-epoch
     run (+0.016 / +0.040). Redrawn samples: 0. Joint-limit violation falls by 0.57 percentage points. Both
     metrics move the same way, so the result is not mixed.
  2. *Overfitting:* none. The lowest val loss is at epoch 300, and 300 is not worse than 200 on any
     validation metric beyond noise. The median coverage moves by −0.001, which equals its B1 noise.
  3. *Clear gain:* Err_post falls 7.1% (noise 2.1%) and the median position error 13.6% (noise 0.22%).
- **Gains per step.** The relative gain per step does not shrink steadily (−8.2% / −10.4% at 75 → 100,
  then −11.2% / −12.8% at 100 → 150). Each step also adds more epochs than the one before.
- **Slopes.** The log-log slope of the last 40% flattens slowly (−0.158 → −0.121). Under cosine this is a
  relative speed, not evidence of convergence.
- **Redrawn samples** (non-finite samples replaced by `--redraw-nonfinite`) are 0 or 1 per run on
  validation (200,000 samples). On test (10⁶ samples) the count rose from 1 to 3 between 50 and 100 epochs
  and is 0 at 200 and 300 (table 9). These counts are tiny, and they show no trend with training length.

CSV: `..._table7_validation_noise.csv`, `..._table8_lengths_validation.csv`.

### Table 9: test (1000 poses)

Euler × 64 with `--redraw-nonfinite`, eval seed 0. The 50-epoch row is the Part A `_gtcheck` re-score,
which is bit-identical to the committed test result and carries `gt_sha256`. The 100- and 200-epoch rows
were the earlier choices; 300 is the chosen length. Per your change, no calibration was
run, so the table has no calibration columns.

| | Err_post mean / median | Err_resim mean | pos err median / p95 (mm) | rot err median / p95 (°) | success 1 mm / 1° | success 10 mm / 5° | joint-limit violation | coverage (median) | redrawn samples | sampling time, 10⁶ samples |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 epochs (committed) | 0.02207 / 0.00989 | 0.00493 | 4.571 / 14.32 | 1.107 / 3.743 | 0.0170 | 0.8221 | 0.0841 | 0.987 | 1 | 100 s |
| 100 epochs | 0.01763 / 0.00737 | 0.00289 | 3.429 / 10.24 | 0.811 / 2.635 | 0.0399 | 0.8929 | 0.0679 | 0.992 | 3 | 102 s |
| 200 epochs | 0.01425 / 0.00575 | 0.00161 | 2.716 / 7.795 | 0.637 / 1.982 | 0.0745 | 0.9289 | 0.0543 | 0.994 | 0 | 102 s |
| **300 epochs (chosen)** | 0.01309 / 0.00534 | 0.00118 | 2.445 / 6.813 | 0.569 / 1.716 | 0.0983 | 0.9403 | 0.0488 | 0.995 | 0 | 102 s |
| 100 vs 50 | −20.1% / −25.5% | −41.4% | −25.0% / −28.5% | −26.7% / −29.6% | +135% | +8.6% | −19.2% | +0.5% | – | – |
| 200 vs 50 | −35.4% / −41.9% | −67.4% | −40.6% / −45.6% | −42.5% / −47.0% | +338% | +13.0% | −35.4% | +0.7% | – | – |
| 300 vs 50 | −40.7% / −46.1% | −76.0% | −46.5% / −52.4% | −48.6% / −54.2% | +478% | +14.4% | −42.0% | +0.8% | – | – |

Test agrees with validation. Against the committed 50-epoch run, the 300-epoch model has a 41% lower
Err_post and a 47% lower median position error. Against the 200-epoch model it is 8.2% and 10.0% lower. Nothing was chosen on test.

CSV: `..._table9_chosen_length_test.csv`.

### Figures

**Figure B1, learning curves, all lengths.**
`experiments/figures/fmpe/learning_curves/partb_learning_curves_fmpe_fr3_6d_e50-300.{png,svg}`. A
linear-axis version of panels (a) and (b) is in `..._e50-300_linear.{png,svg}`. The earlier 50–100 and
50–200 versions are unchanged.

![Part B learning curves](../../experiments/figures/fmpe/learning_curves/partb_learning_curves_fmpe_fr3_6d_e50-300.png)

*How to read it: each line is one training run, coloured and styled by its length:*
- *50 epochs: blue, solid*
- *75: orange, dashed*
- *100: green, dotted*
- *150: yellow, dash-dot*
- *200: pink, dash-dot-dot*
- *300: dark green, long dashes*

*The dot marks each run's last epoch. All panels share the epoch axis (log scale). (a) Validation
flow-matching loss (velocity regression error) on the 20,000 held-out samples, log-log axes. (b) Mean
training loss per epoch, log-log axes, same y range as (a). (c) Learning rate at the end of each epoch.*

The runs coincide for the first few epochs. A longer run then sits above the shorter ones at the same
epoch, because its learning rate is still higher. Each run drops fastest while its own cosine schedule
decays, and each ends lower than the shorter one (3.341 → 3.297 → 3.275 → 3.240 → 3.221 → 3.201). The flat end of
every curve comes from the schedule reaching zero, so it does not by itself show convergence.

**Figure B2, posterior marginals, 50 vs 300 epochs.**
`experiments/figures/fmpe/posterior/partb_posterior_fmpe_fr3_6d_e300.{png,svg}`. The earlier 50 vs 100 and
50 vs 200 versions (`..._e100.*`, `..._e200.*`) are unchanged.

![Part B posterior](../../experiments/figures/fmpe/posterior/partb_posterior_fmpe_fr3_6d_e300.png)

*How to read it: one row per test pose (poses 0, 1 and 2, as in the committed FR3 posterior figure) and one
column per joint. The grey fill is the exact ground-truth marginal (1000 samples). The blue solid outline
is the 50-epoch model and the dark green dashed outline the 300-epoch model, each 1000 Euler × 64 samples with
seed 0 and the same bins. The dashed vertical lines are the URDF joint limits. Above each row are that
pose's test Err_post and median position error for both runs. Err_post is an unbiased MMD² estimate, so it
can fall slightly below zero (−0.0001 on pose 2) when the samples match the ground truth within sampling
noise.*

- **Both runs** find the same modes as the ground truth on all three poses.
- **Err_post falls on every pose:** 0.0193 → 0.0111, 0.0102 → 0.0042 and 0.0015 → −0.0001.
- **Median position error falls on every pose:** 6.06 → 3.52, 4.57 → 2.28 and 2.81 → 1.97 mm.
- **Pose 0**, where the gap is largest, shows the clearest visible difference. The 50-epoch samples
  over-fill narrow peaks that the ground truth does not have, for example on joints 3 and 5, and the
  300-epoch outline lies closer to the grey fill. On the other poses the two outlines are hard to tell
  apart by eye.

### What this run suggests for the other models

This is one model, one task and one seed, so it decides nothing for the others. It does suggest that 50
epochs under cosine is short for the FR3 models, possibly by a factor of six or more. Part A's table 6
already showed cFMPE with the steepest late slope and FMPE α = 0 with the flattest. Only stage 2's own
separate-length runs can show this.

### Files

- `experiments/run_fr3_partb.sh`: the GPU queue (B1, 75, 100, 150, 200, 300, test).
- `experiments/fr3_shared_gt_part_b.py`: tables 7–9 and the figures.
- `experiments/runs/fr3_6d_fmpe_e300_s0/`: the chosen length. `model.pt` is committed.
- `experiments/runs/fr3_6d_fmpe_e100_s0/` and `fr3_6d_fmpe_e200_s0/`: their `model.pt` files were
  committed when each was the choice, and are kept as they are.
- `experiments/runs/fr3_6d_fmpe_e75_s0/` and `fr3_6d_fmpe_e150_s0/`: `config.json`, `log.csv` and
  `summary.json` are committed. Their `model.pt` files are kept locally only, at
  `experiments/runs/fr3_6d_fmpe_e75_s0/model.pt` and `experiments/runs/fr3_6d_fmpe_e150_s0/model.pt`.
- `metrics/results/`:
  - `fr3_6d_fr3_6d_fmpe_s0_partb{,_evalseed1}_eulerx64_val.*`
  - `fr3_6d_fr3_6d_fmpe_e{75,100,150,200,300}_s0_eulerx64_val.*`
  - `fr3_6d_fr3_6d_fmpe_e{100,200,300}_s0_eulerx64.*` (test)

## Part B, stage 2: other models

Stage 2 is done: all seven pairs ran, and no pair hit a problem. With it, Part B is done.
Each model–task pair has its own ladder and its own decision. FMPE uses the ladder 100 → 200 → 300 epochs,
cFMPE uses 75 → 100 → 150 → 200 → 300. Every setting comes from the committed 50-epoch config; only
`epochs` and the run name change (`_e<E>` before `_s0`). Selection is on validation (200 poses, Euler × 64,
`--redraw-nonfinite`, eval seed 0); only the chosen length is evaluated on test (1000 poses).

**One per pair:**

- **Pair 1, FMPE α = 1 3M, fr3_5d: 300 epochs; every step was a clear gain, and 300 may not be
  converged.**
- **Pair 2, FMPE α = 0 3M, fr3_6d: 200 epochs; stopped for overfitting at 300.**
- **Pair 3, FMPE α = 0 3M, fr3_5d: 200 epochs; the ladder reached 300, but 300 vs 200 is only better
  beyond noise, not a clear gain.**
- **Pair 4, cFMPE, fr3_6d: 300 epochs; every step was a clear gain, and 300 may not be converged.**
- **Pair 5, cFMPE, fr3_5d: 300 epochs; every step was a clear gain, and 300 may not be converged.**
- **Pair 6, FMPE α = 1 1M, fr3_6d: 300 epochs; every step was a clear gain, and 300 may not be converged.**
- **Pair 7, FMPE α = 1 1M, fr3_5d: 300 epochs; every step was a clear gain, and 300 may not be converged.**

**Overfitting rule, a tolerance added after pair 1 (your decision).** In pair 1's 300-epoch run, the
lowest validation loss is at epoch 299 (4.5105951), not epoch 300 (4.5105963). The difference is
1.2 × 10⁻⁶ at a learning rate of 3 × 10⁻⁸. The literal rule flagged this as overfitting and chose 200, even
though 300 is 10.5% better than 200 on validation Err_post. From pair 1 on, the last epoch counts as the
lowest when it is within 10⁻⁴ of the run's lowest validation loss (`VAL_TOL` in
`experiments/run_fr3_partb_stage2.py`). For comparison, the final validation loss falls by 0.017 from 200 to
300 epochs. The 200-epoch test evaluation (`fr3_5d_fr3_5d_fmpe_e200_s0_eulerx64.*`) was run under the
literal rule. It is kept, but 200 is not the chosen length.

**Redrawn-sample rule.** "More than 5 × the reference count" uses a reference of at least 1, so with a
reference of 0 a run is flagged above 5 redrawn samples (and always above 10).

### Table 10: validation noise of each committed 50-epoch run (step 0)

The committed run was re-scored on validation with eval seeds 0 and 1. Seed 0 is the reference; the
difference is the noise used to judge each rung.

| pair | model | task | Err_post, seed 0 / seed 1 | noise | median position error (mm), seed 0 / seed 1 | noise | redrawn |
|---|---|---|---|---|---|---|---|
| 1 | FMPE α = 1 3M | fr3_5d | 0.003146 / 0.003164 | 0.58% | 3.127 / 3.143 | 0.52% | 0 / 0 |
| 2 | FMPE α = 0 3M | fr3_6d | 0.022194 / 0.022565 | 1.67% | 7.124 / 7.122 | 0.03% | 0 / 0 |
| 3 | FMPE α = 0 3M | fr3_5d | 0.003187 / 0.003196 | 0.30% | 4.699 / 4.706 | 0.16% | 0 / 0 |
| 4 | cFMPE | fr3_6d | 0.025819 / 0.025956 | 0.53% | 5.557 / 5.548 | 0.15% | 0 / 0 |
| 5 | cFMPE | fr3_5d | 0.003653 / 0.003682 | 0.80% | 3.850 / 3.838 | 0.32% | 0 / 0 |
| 6 | FMPE α = 1 1M | fr3_6d | 0.026035 / 0.026397 | 1.39% | 6.828 / 6.806 | 0.32% | 0 / 0 |
| 7 | FMPE α = 1 1M | fr3_5d | 0.003936 / 0.003958 | 0.54% | 4.341 / 4.335 | 0.14% | 0 / 0 |

In every pair, the noise is well below the 5% and 10% stop thresholds, so the ladder can resolve
gains much smaller than a clear gain.

### Table 11: every length tried, validation (200 poses)

Train times are RTX 3060 Laptop times with the GPU not shared. The 50-epoch run is the committed one; its
time is not a 3060 time and is not compared. "Lowest val" is the epoch of the lowest validation loss.
Changes are against the previous rung.

| pair | epochs | train time | final train / val loss | gap | lowest val | Err_post | median pos. err. (mm) | joint-limit violation | redrawn | Err_post change | pos. err. change | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 50 | (committed) | 4.600 / 4.613 | 0.014 | 50 | 0.003146 | 3.127 | 5.55% | 0 | – | – | reference |
| 1 | 100 | 871 s | 4.533 / 4.563 | 0.029 | 100 | 0.002479 | 2.457 | 4.53% | 0 | −21.2% | −21.4% | clear gain |
| 1 | 200 | 1728 s | 4.498 / 4.528 | 0.030 | 200 | 0.001968 | 2.027 | 3.46% | 0 | −20.6% | −17.5% | clear gain |
| 1 | 300 | 2597 s | 4.482 / 4.511 | 0.029 | 299 (*) | 0.001761 | 1.833 | 3.06% | 0 | −10.5% | −9.6% | clear gain |

| 2 | 50 | (committed) | 4.453 / 4.491 | 0.038 | 50 | 0.022194 | 7.124 | 7.78% | 0 | – | – | reference |
| 2 | 100 | 852 s | 4.368 / 4.441 | 0.073 | 100 | 0.018867 | 4.872 | 6.31% | 0 | −15.0% | −31.6% | clear gain |
| 2 | 200 | 1717 s | 4.299 / 4.420 | 0.121 | 198 (**) | 0.017309 | 3.855 | 5.12% | 0 | −8.3% | −20.9% | clear gain |
| 2 | 300 | 2597 s | 4.206 / 4.466 | 0.259 | 275 | 0.020810 | 3.605 | 4.85% | 0 | +20.2% | −6.5% | **overfitting** |
| 3 | 50 | (committed) | 5.584 / 5.626 | 0.043 | 50 | 0.003187 | 4.699 | 6.16% | 0 | – | – | reference |
| 3 | 100 | 858 s | 5.531 / 5.580 | 0.050 | 100 | 0.002555 | 3.508 | 4.87% | 0 | −19.8% | −25.3% | clear gain |
| 3 | 200 | 1724 s | 5.500 / 5.556 | 0.056 | 200 | 0.002165 | 2.784 | 3.94% | 0 | −15.3% | −20.6% | clear gain |
| 3 | 300 | 2605 s | 5.466 / 5.550 | 0.084 | 297 (***) | 0.002115 | 2.532 | 3.50% | 0 | −2.3% | −9.0% | beyond noise |
| 4 | 50 | (committed, GTX 1650 Ti) | 2.523 / 2.522 | −0.001 | 50 | 0.025819 | 5.557 | 8.41% | 0 | – | – | reference |
| 4 | 75 | 621 s | 2.462 / 2.473 | 0.011 | 75 | 0.023602 | 4.707 | 7.37% | 0 | −8.6% | −15.3% | clear gain |
| 4 | 100 | 829 s | 2.428 / 2.441 | 0.014 | 99 (****) | 0.021586 | 4.133 | 6.75% | 0 | −8.5% | −12.2% | clear gain |
| 4 | 150 | 1253 s | 2.390 / 2.403 | 0.013 | 150 | 0.019249 | 3.568 | 5.92% | 0 | −10.8% | −13.7% | clear gain |
| 4 | 200 | 1669 s | 2.356 / 2.384 | 0.028 | 200 | 0.018172 | 3.228 | 5.31% | 0 | −5.6% | −9.5% | clear gain |
| 4 | 300 | 2513 s | 2.317 / 2.369 | 0.052 | 300 | 0.017116 | 2.825 | 4.61% | 0 | −5.8% | −12.5% | clear gain |
| 5 | 50 | (committed, GTX 1650 Ti) | 3.891 / 3.904 | 0.013 | 50 | 0.003653 | 3.850 | 6.06% | 0 | – | – | reference |
| 5 | 75 | 614 s | 3.846 / 3.877 | 0.030 | 74 (†) | 0.003242 | 3.271 | 5.06% | 1 | −11.3% | −15.0% | clear gain |
| 5 | 100 | 822 s | 3.825 / 3.858 | 0.033 | 100 | 0.002940 | 2.886 | 4.66% | 0 | −9.3% | −11.8% | clear gain |
| 5 | 150 | 1236 s | 3.804 / 3.835 | 0.031 | 150 | 0.002633 | 2.492 | 4.13% | 0 | −10.4% | −13.6% | clear gain |
| 5 | 200 | 1637 s | 3.781 / 3.822 | 0.042 | 200 | 0.002409 | 2.310 | 3.76% | 0 | −8.5% | −7.3% | clear gain |
| 5 | 300 | 2454 s | 3.756 / 3.811 | 0.055 | 300 | 0.002233 | 2.076 | 3.36% | 0 | −7.3% | −10.1% | clear gain |
| 6 | 50 | (committed) | 3.457 / 3.473 | 0.016 | 50 | 0.026035 | 6.828 | 10.38% | 0 | – | – | reference |
| 6 | 100 | 710 s | 3.342 / 3.373 | 0.031 | 100 | 0.021350 | 4.582 | 8.55% | 0 | −18.0% | −32.9% | clear gain |
| 6 | 200 | 1415 s | 3.263 / 3.300 | 0.037 | 198 (‡) | 0.017525 | 3.426 | 7.14% | 0 | −17.9% | −25.2% | clear gain |
| 6 | 300 | 2125 s | 3.227 / 3.264 | 0.036 | 300 | 0.015614 | 3.024 | 6.45% | 0 | −10.9% | −11.7% | clear gain |
| 7 | 50 | (committed) | 4.681 / 4.684 | 0.004 | 50 | 0.003936 | 4.341 | 7.93% | 0 | – | – | reference |
| 7 | 100 | 685 s | 4.596 / 4.616 | 0.020 | 100 | 0.003082 | 3.158 | 6.28% | 0 | −21.7% | −27.3% | clear gain |
| 7 | 200 | 1373 s | 4.547 / 4.567 | 0.021 | 200 | 0.002355 | 2.470 | 5.00% | 0 | −23.6% | −21.8% | clear gain |
| 7 | 300 | 2060 s | 4.522 / 4.542 | 0.020 | 300 | 0.002044 | 2.209 | 4.35% | 0 | −13.2% | −10.6% | clear gain |

(*) Within the 10⁻⁴ tolerance: epoch 300 is 1.2 × 10⁻⁶ above epoch 299.
(**) Within the 10⁻⁴ tolerance: epoch 200 is 3.5 × 10⁻⁵ above epoch 198. Under the literal rule this run
would also have been flagged, and pair 2's chosen length would have been 100.
(***) Within the 10⁻⁴ tolerance: epoch 300 is 1.9 × 10⁻⁶ above epoch 297.
(****) Within the 10⁻⁴ tolerance: epoch 100 is 2.0 × 10⁻⁵ above epoch 99. Under the literal rule, pair 4
would have stopped here with 75 epochs chosen.
(†) Within the 10⁻⁴ tolerance: epoch 75 is 1.5 × 10⁻⁵ above epoch 74. Under the literal rule, pair 5
would have stopped at its first rung, and the chosen length would have stayed at 50.
(‡) Within the 10⁻⁴ tolerance: epoch 200 is 9.5 × 10⁻⁶ above epoch 198. Under the literal rule, pair 6
would have stopped here with 100 epochs chosen.

Pair 1 shows no problems: losses are finite at every epoch, nothing was redrawn, and the joint-limit
violation falls at every rung. The gap between validation and training loss stays near 0.03 from 100 to 300
epochs, unlike fr3_6d, where it grew to 0.058, so there is no sign of overfitting. The 300 vs 200 step is
smaller than the earlier ones but still a clear gain on Err_post (−10.5%, noise 0.58%). The position error
falls 9.6%, just short of 10%, and is not worse. The config diffs against the committed run are empty
apart from `epochs` and the run name.

Pair 2 overfits at 300 epochs, on both counts of the rule. First, its lowest validation loss is at epoch
275, and the last epoch is 1.4 × 10⁻³ above it, 14 times the tolerance. Second, its validation Err_post is
20.2% worse than at 200 (noise 1.67%). The median position error still falls 6.5%, which is not a clear
gain and does not make the step mixed. The train–validation gap doubles at every step (0.038 → 0.073 →
0.121 → 0.259), much faster than for α = 1 on the same task (0.022 → 0.058 at 300). The training loss keeps
falling while the validation loss turns up. There are no problems: losses are finite, nothing was redrawn,
and the joint-limit violation falls at every rung. Empty config diffs again.

Pair 3 slows down at 300 without overfitting. Both metrics are still better beyond noise (Err_post −2.3%
against a noise of 0.30%, position error −9.0% against 0.16%). Neither reaches a clear gain (5% / 10%), so
the chosen length is 200, the longest clear gain. The ladder ends at 300, so there is no further rung. The
gap grows from 0.056 to 0.084 between 200 and 300, faster than before, but the validation loss is still at
its lowest at the end. The same model on fr3_6d (pair 2) overfits at 300. There are no problems, and the
config diffs are empty.

Pair 4 (cFMPE) improves at every rung. The 300 vs 200 step is still a clear gain on position error
(−12.5%, noise 0.15%), and Err_post falls 5.8% (noise 0.53%), so 300 may not be converged. The
train–validation gap stays small: it is about zero for the committed run and 0.052 at 300. The config diffs
show only `gpu`: the committed run used a GTX 1650 Ti and every new run used the RTX 3060 Laptop. The
cFMPE losses are on a different scale from FMPE's, because cFMPE averages over its prior family, so they
are not compared across models. There are no problems; the largest epoch-to-epoch rise is +0.018 in train
loss and +0.064 in val loss, both in the 300-epoch run, and both recover.

Pair 5 (cFMPE on fr3_5d) behaves like pair 4. Every rung is a clear gain. At 300 vs 200, Err_post falls
7.3% (noise 0.80%) and the position error 10.1% (noise 0.32%), so 300 may not be converged. The 75-epoch run
redrew 1 non-finite sample. That is below the problem threshold: the reference has 0, which counts as 1, so
the threshold is above 5. No other rung redrew any. The gap grows slowly, from 0.013 to 0.055. Again the
config diffs show only `gpu`.

Pair 6 (the 1M FMPE α = 1 on fr3_6d) gains clearly at every rung, and the 300 vs 200 step is still large
(Err_post −10.9% against a noise of 1.39%, position error −11.7% against 0.32%), so 300 may not be
converged. The train–validation gap is the smallest of any FMPE pair and stops growing: 0.016 at 50,
0.031 at 100, then 0.037 and 0.036 at 200 and 300. There are no problems: losses are finite, nothing was
redrawn, and the joint-limit violation falls at every rung. The config diffs are empty.

Pair 7 (the 1M on fr3_5d) looks like pair 6. Every rung is a clear gain, and 300 vs 200 is still one on
both metrics (Err_post −13.2% against a noise of 0.54%, position error −10.6% against 0.14%), so 300 may
not be converged. Every run has its lowest validation loss at its last epoch, so the tolerance was not
needed. The gap stays at about 0.02 from 100 epochs on. No problems, and empty config diffs.

### Table 12: chosen lengths, test (1000 poses)

| pair | model | task | epochs | Err_post | median pos. err. (mm) | joint-limit violation | coverage (median) | redrawn |
|---|---|---|---|---|---|---|---|---|
| 1 | FMPE α = 1 3M | fr3_5d | 50 (committed) | 0.003194 | 3.297 | 6.00% | 0.983 | 0 |
| 1 | FMPE α = 1 3M | fr3_5d | **300 (chosen)** | 0.001663 | 1.891 | 3.37% | 0.984 | 0 |
| 1 | | | 300 vs 50 | −47.9% | −42.6% | −43.9% | +0.1% | – |

| 2 | FMPE α = 0 3M | fr3_6d | 50 (committed) | 0.023778 | 7.361 | 8.46% | 0.977 | 0 |
| 2 | FMPE α = 0 3M | fr3_6d | **200 (chosen)** | 0.017947 | 4.036 | 5.84% | 0.991 | 0 |
| 2 | | | 200 vs 50 | −24.5% | −45.2% | −31.0% | +1.5% | – |
| 3 | FMPE α = 0 3M | fr3_5d | 50 (committed) | 0.003250 | 4.903 | 6.51% | 0.982 | 0 |
| 3 | FMPE α = 0 3M | fr3_5d | **200 (chosen)** | 0.002107 | 2.883 | 4.19% | 0.984 | 0 |
| 3 | | | 200 vs 50 | −35.2% | −41.2% | −35.7% | +0.2% | – |
| 4 | cFMPE | fr3_6d | 50 (committed) | 0.027475 | 5.947 | 9.15% | 0.962 | 0 |
| 4 | cFMPE | fr3_6d | **300 (chosen)** | 0.018088 | 3.040 | 5.27% | 0.987 | 0 |
| 4 | | | 300 vs 50 | −34.2% | −48.9% | −42.4% | +2.6% | – |
| 5 | cFMPE | fr3_5d | 50 (committed) | 0.003885 | 4.039 | 6.26% | 0.980 | 0 |
| 5 | cFMPE | fr3_5d | **300 (chosen)** | 0.002253 | 2.161 | 3.59% | 0.982 | 0 |
| 5 | | | 300 vs 50 | −42.0% | −46.5% | −42.6% | +0.3% | – |
| 6 | FMPE α = 1 1M | fr3_6d | 50 (committed, `_gtcheck`) | 0.028105 | 6.943 | 11.26% | 0.970 | 0 |
| 6 | FMPE α = 1 1M | fr3_6d | **300 (chosen)** | 0.016363 | 3.111 | 7.09% | 0.993 | 0 |
| 6 | | | 300 vs 50 | −41.8% | −55.2% | −37.1% | +2.4% | – |

| 7 | FMPE α = 1 1M | fr3_5d | 50 (committed, `_gtcheck`) | 0.004136 | 4.488 | 8.35% | 0.980 | 0 |
| 7 | FMPE α = 1 1M | fr3_5d | **300 (chosen)** | 0.002073 | 2.258 | 4.71% | 0.985 | 0 |
| 7 | | | 300 vs 50 | −49.9% | −49.7% | −43.6% | +0.5% | – |

The 50-epoch rows of pairs 6 and 7 are the Part A `_gtcheck` re-scores of the committed runs, which carry
`gt_sha256`.

Test agrees with validation for every pair. Pair 1's 300-epoch model roughly halves both errors against
the committed run. Pair 2's 200-epoch model gains less on Err_post (−25%) than on position error (−45%).
At its chosen length it is still well behind α = 1 on fr3_6d (stage 1, 300 epochs: test Err_post 0.01309,
median position error 2.445 mm). Pair 3's 200-epoch model is also behind α = 1 on fr3_5d (pair 1, 300 epochs:
Err_post 0.001663, median position error 1.891 mm). cFMPE at 300 epochs (test Err_post 0.01809) is
about level with FMPE α = 0 at 200 (0.01795) and behind FMPE α = 1 at 300 (0.01309) on fr3_6d. On fr3_5d
the order is the same: FMPE α = 1 (0.001663), then FMPE α = 0 (0.002107) and cFMPE (0.002253). The 1M
FMPE α = 1 at 300 epochs (pair 6: Err_post 0.01636, position error 3.111 mm) is behind the 3M at 300
(0.01309, 2.445 mm), but ahead of FMPE α = 0 and cFMPE on fr3_6d. On fr3_5d the 1M at 300 (pair 7:
0.002073, 2.258 mm) is also behind the 3M (0.001663, 1.891 mm), and about level with FMPE α = 0 at 200
(0.002107, 2.883 mm) on Err_post.

### Table 13: summary

| | model | task | chosen length | stop reason | train time of the ladder |
|---|---|---|---|---|---|
| stage 1 | FMPE α = 1 3M | fr3_6d | 300 | reached 300; still a clear gain, may not be converged | – |
| pair 1 | FMPE α = 1 3M | fr3_5d | 300 | reached 300; still a clear gain, may not be converged | 5196 s |
| pair 2 | FMPE α = 0 3M | fr3_6d | 200 | overfitting at 300 (val loss turns up after epoch 275; Err_post +20%) | 5166 s |
| pair 3 | FMPE α = 0 3M | fr3_5d | 200 | reached 300; 300 vs 200 better beyond noise but not a clear gain | 5186 s |
| pair 4 | cFMPE | fr3_6d | 300 | reached 300; still a clear gain, may not be converged | 6885 s |
| pair 5 | cFMPE | fr3_5d | 300 | reached 300; still a clear gain, may not be converged | 6763 s |
| pair 6 | FMPE α = 1 1M | fr3_6d | 300 | reached 300; still a clear gain, may not be converged | 4250 s |
| pair 7 | FMPE α = 1 1M | fr3_5d | 300 | reached 300; still a clear gain, may not be converged | 4118 s |

The full table, with all metrics, is in
`metrics/analysis/fr3_shared_ground_truth_convergence_seeds_stage2_summary.csv`.

The seven ladders trained for 37,564 s (10.4 h) in total, all on the RTX 3060 Laptop with the GPU not
shared. No pair had a problem: every loss was finite, no loss spike failed to recover, at most 1 sample
was redrawn per run, and the joint-limit violation fell at every rung. Only pair 2 stopped early, for
overfitting at 300. Pair 3 reached 300 without a clear gain there. Every other pair, and stage 1, chose
300 and may not be converged. The 10⁻⁴ tolerance decided the outcome in pairs 1, 2, 4, 5 and 6; under the
literal rule each would have stopped one rung earlier.

### Does 1M close the gap to 3M?

No. Both models are FMPE α = 1 at their chosen length of 300 epochs, scored on test:

| task | epochs | 3M Err_post | 1M Err_post | 1M vs 3M | 3M median pos. err. (mm) | 1M median pos. err. (mm) | 1M vs 3M |
|---|---|---|---|---|---|---|---|
| fr3_6d | 50 (committed) | 0.02207 | 0.02811 | +27.4% | 4.571 | 6.943 | +51.9% |
| fr3_6d | 300 | 0.01309 | 0.01636 | +25.0% | 2.445 | 3.111 | +27.2% |
| fr3_5d | 50 (committed) | 0.003194 | 0.004136 | +29.5% | 3.297 | 4.488 | +36.1% |
| fr3_5d | 300 | 0.001663 | 0.002073 | +24.7% | 1.891 | 2.258 | +19.4% |

Longer training narrows the position-error gap (from +52% to +27% on fr3_6d, from +36% to +19% on fr3_5d),
but the Err_post gap stays at about 25% on both tasks. The 1M at 300 epochs does not reach the 3M at 300.
On fr3_6d it lands between the 3M at 100 and at 200 epochs (table 9: 0.01763 and 0.01425).

### Does more capacity look needed?

It looks worth testing; it was not started. Three things point that way. First, the step from 1M to 3M
still buys about 25% in Err_post at equal length on both tasks, so the model is not yet saturated at 1M.
Second, the 1M's train–validation gap stays small and flat (0.02 to 0.04), the sign of a model limited by
capacity rather than by data. Third, the 3M α = 1 is still improving at 300 epochs on both tasks without
overfitting (its gap is 0.058 at 300 on fr3_6d). That last point also means the next step is not purely
about capacity: 3M at 300 may not be converged, so a larger model and a longer schedule would need to be
separated. For FMPE α = 0, more capacity is less promising: the 3M already overfits on fr3_6d at 300.

### Figures

**Figure B3, pair 1 learning curves.**
`experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_fmpe.{png,svg}`. The colours
and line styles per length are the same as in stage 1.

![Pair 1 learning curves](../../experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_fmpe.png)

Every length follows the same curve until its own cosine decay, and each longer run ends lower. The ends of
the 200- and 300-epoch curves are close, matching the smaller 300 vs 200 gain.

**Figure B4, pair 1 posterior marginals, 50 vs 300 epochs, test poses 0–2.**
`experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_fmpe_e300.{png,svg}`

![Pair 1 posterior](../../experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_fmpe_e300.png)

Err_post falls on every pose (0.0036 → 0.0021, 0.0014 → 0.0010, 0.0002 → −0.0001; a slightly negative value
is the unbiased MMD² estimate within sampling noise). The median position error also falls on every pose
(4.24 → 2.48, 3.28 → 1.87, 2.61 → 1.32 mm). The clearest visible change is on pose 0, joints 3 and 5, where
the 50-epoch samples are flatter than the ground truth.

**Figure B5, pair 2 learning curves.**
`experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_6d_fmpe_a0.{png,svg}`

![Pair 2 learning curves](../../experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_6d_fmpe_a0.png)

Panel (a) shows the overfitting: the 300-epoch validation curve ends above the 200-epoch one. In panel (b)
its training loss ends lowest of all.

**Figure B6, pair 2 posterior marginals, 50 vs 200 epochs, test poses 0–2.**
`experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_6d_fmpe_a0_e200.{png,svg}`

![Pair 2 posterior](../../experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_6d_fmpe_a0_e200.png)

Err_post falls on every pose (0.0245 → 0.0143, 0.0103 → 0.0045, 0.0031 → 0.0009), and so does the median
position error (10.43 → 5.23, 7.81 → 3.47, 5.18 → 3.00 mm). The clearest change is again on pose 0,
joints 3 and 5, where the 50-epoch samples put too much mass in the middle of the range.

**Figure B7, pair 3 learning curves.**
`experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_fmpe_a0.{png,svg}`

![Pair 3 learning curves](../../experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_fmpe_a0.png)

The 200- and 300-epoch validation curves end almost on top of each other, matching the small 300 vs 200
step. The 300-epoch training loss still ends lower.

**Figure B8, pair 3 posterior marginals, 50 vs 200 epochs, test poses 0–2.**
`experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_fmpe_a0_e200.{png,svg}`

![Pair 3 posterior](../../experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_fmpe_a0_e200.png)

Err_post falls on every pose (0.0037 → 0.0030, 0.0017 → 0.0007, 0.0001 → −0.0001), and so does the median
position error (6.28 → 3.99, 5.07 → 2.45, 3.69 → 2.45 mm). The two outlines are close on poses 1 and 2. On
pose 0, the 50-epoch samples are again too high in the middle of joint 5.

**Figure B9, pair 4 learning curves.**
`experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_6d_cfmpe.{png,svg}`

![Pair 4 learning curves](../../experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_6d_cfmpe.png)

All six lengths share one curve until each one's own cosine decay, and each longer run ends lower on
validation. The evenly spaced end points match a ladder where every step is still a clear gain.

**Figure B10, pair 4 posterior marginals at the nominal prior, 50 vs 300 epochs, test poses 0–2.**
`experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_6d_cfmpe_e300.{png,svg}`

![Pair 4 posterior](../../experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_6d_cfmpe_e300.png)

Err_post falls on every pose (0.0236 → 0.0135, 0.0057 → 0.0030, 0.0031 → 0.0006), and so does the median
position error (9.02 → 5.67, 6.63 → 3.39, 4.78 → 2.16 mm). On pose 0, the 50-epoch samples have peaks the
ground truth does not have: one near 0.6 rad on joint 3, and one in the middle of joint 5. The 300-epoch
outline follows the grey fill more closely.

**Figure B11, pair 5 learning curves.**
`experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_cfmpe.{png,svg}`

![Pair 5 learning curves](../../experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_cfmpe.png)

As for pair 4, each longer run ends lower on validation, with no sign of the curves flattening by 300.

**Figure B12, pair 5 posterior marginals at the nominal prior, 50 vs 300 epochs, test poses 0–2.**
`experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_cfmpe_e300.{png,svg}`

![Pair 5 posterior](../../experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_cfmpe_e300.png)

Err_post falls on every pose (0.0046 → 0.0036, 0.0008 → 0.0006, 0.0003 → 0.0001), and so does the median
position error (6.57 → 3.53, 4.02 → 2.73, 2.68 → 1.43 mm). The visible change is again mostly on pose 0,
in the middle of joint 5.

**Figure B13, pair 6 learning curves.**
`experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_6d_fmpe_p1000000.{png,svg}`

![Pair 6 learning curves](../../experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_6d_fmpe_p1000000.png)

Each longer run ends lower on validation; the 200- and 300-epoch end points are closer together than the
earlier ones, but the gap between them is still a clear gain on both metrics.

**Figure B14, pair 6 posterior marginals, 50 vs 300 epochs, test poses 0–2.**
`experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_6d_fmpe_p1000000_e300.{png,svg}`

![Pair 6 posterior](../../experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_6d_fmpe_p1000000_e300.png)

Err_post falls on every pose (0.0214 → 0.0119, 0.0121 → 0.0077, 0.0038 → −0.0001), and so does the median
position error (7.81 → 4.05, 6.74 → 2.75, 6.38 → 2.04 mm). On pose 0, the 50-epoch samples are again too
high in the middle of joint 5, and put a little mass on joint 7 just past its upper limit.

**Figure B15, pair 7 learning curves.**
`experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_fmpe_p1000000.{png,svg}`

![Pair 7 learning curves](../../experiments/figures/fmpe/learning_curves/partb_stage2_learning_curves_fr3_5d_fmpe_p1000000.png)

As for pair 6, each longer run ends lower on validation, and the training and validation curves stay close
together.

**Figure B16, pair 7 posterior marginals, 50 vs 300 epochs, test poses 0–2.**
`experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_fmpe_p1000000_e300.{png,svg}`

![Pair 7 posterior](../../experiments/figures/fmpe/posterior/partb_stage2_posterior_fr3_5d_fmpe_p1000000_e300.png)

Err_post falls on every pose (0.0037 → 0.0021, 0.0019 → 0.0014, 0.0003 → −0.0002), and so does the median
position error (5.02 → 2.99, 4.06 → 2.43, 2.96 → 1.84 mm). The two outlines are already close to the ground
truth at 50 epochs; the clearest change is on pose 0, joint 5, where the 50-epoch samples are too high in
the middle.

### Files

- `experiments/run_fr3_partb_stage2.py`: the stage 2 driver. It runs step 0, the ladder, the checks and
  the test evaluation of the chosen length, and writes
  `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_stage2_pair<N>.json`.
- `experiments/fr3_partb_stage2_report.py`: tables 10–13 (`..._stage2_{noise,ladder,test,summary}.csv`) and
  the figures.
- `experiments/runs/fr3_5d_fmpe_e300_s0/`: the chosen length; `model.pt` is committed.
  `fr3_5d_fmpe_e{100,200}_s0/`: `config.json`, `log.csv` and `summary.json` only.
- `metrics/results/fr3_5d_fr3_5d_fmpe_s0_partb{,_evalseed1}_eulerx64_val.*`,
  `fr3_5d_fr3_5d_fmpe_e{100,200,300}_s0_eulerx64_val.*`, and `fr3_5d_fr3_5d_fmpe_e{200,300}_s0_eulerx64.*`
  (test).
- `experiments/runs/fr3_6d_fmpe_a0_e200_s0/`: pair 2's chosen length; `model.pt` is committed.
  `fr3_6d_fmpe_a0_e{100,300}_s0/`: `config.json`, `log.csv` and `summary.json` only.
- `metrics/results/fr3_6d_fr3_6d_fmpe_a0_s0_partb{,_evalseed1}_eulerx64_val.*`,
  `fr3_6d_fr3_6d_fmpe_a0_e{100,200,300}_s0_eulerx64_val.*`, and `fr3_6d_fr3_6d_fmpe_a0_e200_s0_eulerx64.*`
  (test).
- `experiments/runs/fr3_5d_fmpe_a0_e200_s0/`: pair 3's chosen length; `model.pt` is committed.
  `fr3_5d_fmpe_a0_e{100,300}_s0/`: `config.json`, `log.csv` and `summary.json` only.
- `metrics/results/fr3_5d_fr3_5d_fmpe_a0_s0_partb{,_evalseed1}_eulerx64_val.*`,
  `fr3_5d_fr3_5d_fmpe_a0_e{100,200,300}_s0_eulerx64_val.*`, and `fr3_5d_fr3_5d_fmpe_a0_e200_s0_eulerx64.*`
  (test).
- `experiments/runs/fr3_6d_cfmpe_e300_s0/`: pair 4's chosen length; `model.pt` is committed.
  `fr3_6d_cfmpe_e{75,100,150,200}_s0/`: `config.json`, `log.csv` and `summary.json` only.
- `metrics/results/fr3_6d_fr3_6d_cfmpe_s0_partb{,_evalseed1}_width1-1-1-1-1-1-1_eulerx64_val.*`,
  `fr3_6d_fr3_6d_cfmpe_e{75,100,150,200,300}_s0_width1-1-1-1-1-1-1_eulerx64_val.*`, and
  `fr3_6d_fr3_6d_cfmpe_e300_s0_width1-1-1-1-1-1-1_eulerx64.*` (test).
- `experiments/runs/fr3_5d_cfmpe_e300_s0/`: pair 5's chosen length; `model.pt` is committed.
  `fr3_5d_cfmpe_e{75,100,150,200}_s0/`: `config.json`, `log.csv` and `summary.json` only.
- `metrics/results/fr3_5d_fr3_5d_cfmpe_s0_partb{,_evalseed1}_width1-1-1-1-1-1-1_eulerx64_val.*`,
  `fr3_5d_fr3_5d_cfmpe_e{75,100,150,200,300}_s0_width1-1-1-1-1-1-1_eulerx64_val.*`, and
  `fr3_5d_fr3_5d_cfmpe_e300_s0_width1-1-1-1-1-1-1_eulerx64.*` (test).
- `experiments/runs/fr3_6d_fmpe_p1000000_e300_s0/`: pair 6's chosen length; `model.pt` is committed.
  `fr3_6d_fmpe_p1000000_e{100,200}_s0/`: `config.json`, `log.csv` and `summary.json` only.
- `metrics/results/fr3_6d_fr3_6d_fmpe_p1000000_s0_partb{,_evalseed1}_eulerx64_val.*`,
  `fr3_6d_fr3_6d_fmpe_p1000000_e{100,200,300}_s0_eulerx64_val.*`, and
  `fr3_6d_fr3_6d_fmpe_p1000000_e300_s0_eulerx64.*` (test).
- `experiments/runs/fr3_5d_fmpe_p1000000_e300_s0/`: pair 7's chosen length; `model.pt` is committed.
  `fr3_5d_fmpe_p1000000_e{100,200}_s0/`: `config.json`, `log.csv` and `summary.json` only.
- `metrics/results/fr3_5d_fr3_5d_fmpe_p1000000_s0_partb{,_evalseed1}_eulerx64_val.*`,
  `fr3_5d_fr3_5d_fmpe_p1000000_e{100,200,300}_s0_eulerx64_val.*`, and
  `fr3_5d_fr3_5d_fmpe_p1000000_e300_s0_eulerx64.*` (test).

## Part C: three model seeds

**Answer.** The seed spread is small: the largest Err_post range over three seeds is 4.87 × 10⁻⁴ (cFMPE on
fr3_6d), below 5 × 10⁻⁴. All six model comparisons per task are larger than the seed spread on both
Err_post and median position error.

*Corrected after Part C.* The 5 × 10⁻⁴ used here is a per-pose number, not the uncertainty of a mean: it is
the upper quartile of the oracle's per-pose Err_post on fr3_6d (q3 = 5.03 × 10⁻⁴; on fr3_5d q3 =
2.41 × 10⁻⁴, `metrics/results/fr3_*_oracle.json`). The standard error of the oracle's 1000-pose mean,
recomputed from the per-pose values (`metrics/results/fr3_*_oracle.npz`, key `err_post`, sample std /
√1000), is 3.39 × 10⁻⁵ on fr3_6d and 1.50 × 10⁻⁵ on fr3_5d. An earlier version of this section called the
fr3_5d Err_post differences of about 4.1 × 10⁻⁴ "below the oracle noise"; they are below the per-pose q3
of fr3_6d, but about 27 times the standard error of the oracle's mean on fr3_5d. The seed-range verdicts are
unchanged, and no measured value changed. A proper test of model differences (a paired bootstrap over poses)
is left to the later calibration and uncertainty task.

Each pair is one model on one task at its Part B chosen length. Seed 0 is the committed Part B run, and
its Part B test result is reused, not re-run. Seeds 1 and 2 are new runs with `--data-seed 0`, so all three
seeds of a pair train on the same training and validation data and differ only in the model seed. Every
other setting comes from the seed-0 `config.json`; only `--seed`, `--data-seed` and the run name change.
Each run is scored on test (1000 poses) with Euler × 64, eval seed 0 and `--redraw-nonfinite`, cFMPE at
its nominal prior. Every result carries the verified test ground truth (fr3_6d `711109df…`, fr3_5d
`bf60146d…`). No calibration was run in Part C. The cosine schedule (the default) was used throughout.

Each model is at its own chosen length: FMPE α = 0 at 200 epochs, every other model at 300.

**C1.** `experiments/train_fmpe.py` and `experiments/train_conditional_fmpe.py` take `--data-seed`
(default: `--seed`). The training data use seed 10000 + data seed, the validation data 20000 + data seed,
which is what both scripts did before with the model seed. `config.json` now records `seed`, `data_seed`
and the sha256 of the training and validation arrays (`data_sha256`).

**C2, default check.** For the four seed-0 runs below, the training and validation data were rebuilt
without training, in three ways: with the new code and no `--data-seed`, with `--data-seed 0`, and with the
call the scripts made before the change. All three builds are identical for every run. As evidence that
this is the data the runs trained on, the normalization buffers (x and y mean and std) stored in each run's
`model.pt` were recomputed from the rebuilt training data; they match exactly, with a largest absolute
difference of 0.

| seed-0 run | training sha256 | validation sha256 | three builds identical | normalization exact |
|---|---|---|---|---|
| `fr3_6d_fmpe_e300_s0` | `ad55692ddf09…` | `15f51f1bee0b…` | yes | yes |
| `fr3_5d_fmpe_e300_s0` | `baea209ab96d…` | `909faa33ccb7…` | yes | yes |
| `fr3_6d_cfmpe_e300_s0` | `10314788fd0f…` | `0ee2712cee6c…` | yes | yes |
| `fr3_5d_cfmpe_e300_s0` | `479e1be6f9fd…` | `c93823ca5536…` | yes | yes |

### Table 14: data identity

| pair | model | task | model seed | data seed | training sha256 | validation sha256 | identical to seed 0 |
|---|---|---|---|---|---|---|---|
| 1 | FMPE α = 1 3M | fr3_6d | 0 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 1 | FMPE α = 1 3M | fr3_6d | 1 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 1 | FMPE α = 1 3M | fr3_6d | 2 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 2 | FMPE α = 1 3M | fr3_5d | 0 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 2 | FMPE α = 1 3M | fr3_5d | 1 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 2 | FMPE α = 1 3M | fr3_5d | 2 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 3 | FMPE α = 0 3M | fr3_6d | 0 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 3 | FMPE α = 0 3M | fr3_6d | 1 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 3 | FMPE α = 0 3M | fr3_6d | 2 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 4 | FMPE α = 0 3M | fr3_5d | 0 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 4 | FMPE α = 0 3M | fr3_5d | 1 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 4 | FMPE α = 0 3M | fr3_5d | 2 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 5 | cFMPE | fr3_6d | 0 | 0 | `10314788fd0f…` | `0ee2712cee6c…` | yes |
| 5 | cFMPE | fr3_6d | 1 | 0 | `10314788fd0f…` | `0ee2712cee6c…` | yes |
| 5 | cFMPE | fr3_6d | 2 | 0 | `10314788fd0f…` | `0ee2712cee6c…` | yes |
| 6 | cFMPE | fr3_5d | 0 | 0 | `479e1be6f9fd…` | `c93823ca5536…` | yes |
| 6 | cFMPE | fr3_5d | 1 | 0 | `479e1be6f9fd…` | `c93823ca5536…` | yes |
| 6 | cFMPE | fr3_5d | 2 | 0 | `479e1be6f9fd…` | `c93823ca5536…` | yes |
| 7 | FMPE α = 1 1M | fr3_6d | 0 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 7 | FMPE α = 1 1M | fr3_6d | 1 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 7 | FMPE α = 1 1M | fr3_6d | 2 | 0 | `ad55692ddf09…` | `15f51f1bee0b…` | yes |
| 8 | FMPE α = 1 1M | fr3_5d | 0 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 8 | FMPE α = 1 1M | fr3_5d | 1 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |
| 8 | FMPE α = 1 1M | fr3_5d | 2 | 0 | `baea209ab96d…` | `909faa33ccb7…` | yes |

All 24 runs trained on their pair's seed-0 data. The seed-0 hashes are of the data rebuilt by the new code
(C2); the hashes of seeds 1 and 2 are the ones their own training run recorded in `config.json`. The three
FMPE models on a task share one data set; cFMPE draws its own, over the prior family. Full hashes are in
`metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_data.csv`.

### Table 15: per-seed test results

Train time is in seconds on the RTX 3060 Laptop, with the GPU not shared; seed 0's is its Part B time.
Losses are those of the last epoch; the gap is validation minus training. cFMPE losses are over the prior
family and cannot be compared with FMPE losses. Err_post and Err_resim are means over the test poses
(Err_post med. is the median); position (mm) and rotation (°) errors are the median and p95 over all
samples. JLV is the joint-limit violation rate, cov. the median coverage, redr. the number of redrawn
samples.

| pair | model | task | seed | train (s) | train / val loss | gap | lowest-val epoch | flag | Err_post | Err_post med. | Err_resim | pos. med. | pos. p95 | rot. med. | rot. p95 | 1 mm/1° | 10 mm/5° | JLV | cov. | redr. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | FMPE α = 1 3M | fr3_6d | 0 | 2613 | 3.144 / 3.201 | 0.058 | 300 | no | 0.013090 | 0.005338 | 0.001182 | 2.445 | 6.813 | 0.569 | 1.716 | 9.83% | 94.03% | 4.88% | 0.995 | 0 |
| 1 | FMPE α = 1 3M | fr3_6d | 1 | 2542 | 3.146 / 3.196 | 0.049 | 299 | no | 0.012930 | 0.005202 | 0.001188 | 2.431 | 6.795 | 0.564 | 1.699 | 9.96% | 94.00% | 4.89% | 0.995 | 0 |
| 1 | FMPE α = 1 3M | fr3_6d | 2 | 2541 | 3.145 / 3.202 | 0.057 | 299 | no | 0.012839 | 0.005338 | 0.001169 | 2.439 | 6.786 | 0.568 | 1.744 | 9.98% | 93.99% | 4.88% | 0.995 | 0 |
| 2 | FMPE α = 1 3M | fr3_5d | 0 | 2597 | 4.482 / 4.511 | 0.029 | 299 | no | 0.001663 | 0.000739 | 0.000152 | 1.891 | 5.436 | 0.276 | 0.828 | 18.18% | 96.07% | 3.37% | 0.984 | 0 |
| 2 | FMPE α = 1 3M | fr3_5d | 1 | 2548 | 4.482 / 4.507 | 0.025 | 300 | no | 0.001635 | 0.000748 | 0.000140 | 1.890 | 5.367 | 0.275 | 0.815 | 18.10% | 96.14% | 3.33% | 0.985 | 0 |
| 2 | FMPE α = 1 3M | fr3_5d | 2 | 2542 | 4.479 / 4.513 | 0.034 | 299 | no | 0.001698 | 0.000798 | 0.000153 | 1.921 | 5.546 | 0.279 | 0.847 | 17.71% | 95.95% | 3.44% | 0.984 | 0 |
| 3 | FMPE α = 0 3M | fr3_6d | 0 | 1717 | 4.299 / 4.420 | 0.121 | 198 | no | 0.017947 | 0.008136 | 0.002979 | 4.036 | 11.737 | 1.010 | 3.183 | 2.32% | 87.49% | 5.84% | 0.991 | 0 |
| 3 | FMPE α = 0 3M | fr3_6d | 1 | 1702 | 4.297 / 4.419 | 0.122 | 198 | no | 0.018252 | 0.008176 | 0.002927 | 4.064 | 11.799 | 0.986 | 3.173 | 2.37% | 87.44% | 5.84% | 0.991 | 0 |
| 3 | FMPE α = 0 3M | fr3_6d | 2 | 1697 | 4.295 / 4.427 | 0.132 | 197 | yes¹ | 0.018397 | 0.007992 | 0.002889 | 4.156 | 12.183 | 1.026 | 3.196 | 2.22% | 86.67% | 5.93% | 0.991 | 0 |
| 4 | FMPE α = 0 3M | fr3_5d | 0 | 1724 | 5.500 / 5.556 | 0.056 | 200 | no | 0.002107 | 0.000923 | 0.000341 | 2.883 | 8.495 | 0.440 | 1.438 | 7.28% | 93.43% | 4.19% | 0.984 | 0 |
| 4 | FMPE α = 0 3M | fr3_5d | 1 | 1696 | 5.498 / 5.556 | 0.058 | 198 | no | 0.002035 | 0.000918 | 0.000355 | 2.933 | 8.505 | 0.449 | 1.442 | 6.89% | 93.44% | 4.21% | 0.983 | 0 |
| 4 | FMPE α = 0 3M | fr3_5d | 2 | 1692 | 5.497 / 5.554 | 0.057 | 198 | no | 0.002098 | 0.000936 | 0.000343 | 2.970 | 8.625 | 0.451 | 1.447 | 6.90% | 93.30% | 4.25% | 0.984 | 0 |
| 5 | cFMPE | fr3_6d | 0 | 2513 | 2.317 / 2.369 | 0.052 | 300 | no | 0.018088 | 0.008591 | 0.002264 | 3.040 | 11.335 | 0.690 | 2.769 | 7.85% | 89.46% | 5.27% | 0.987 | 0 |
| 5 | cFMPE | fr3_6d | 1 | 2491 | 2.328 / 2.366 | 0.039 | 299 | no | 0.018109 | 0.009517 | 0.002390 | 2.987 | 11.368 | 0.685 | 2.805 | 7.99% | 89.46% | 5.25% | 0.987 | 0 |
| 5 | cFMPE | fr3_6d | 2 | 2473 | 2.322 / 2.375 | 0.053 | 295 | yes¹ | 0.018576 | 0.008982 | 0.002309 | 3.003 | 11.315 | 0.689 | 2.715 | 7.81% | 89.59% | 5.14% | 0.988 | 0 |
| 6 | cFMPE | fr3_5d | 0 | 2454 | 3.756 / 3.811 | 0.055 | 300 | no | 0.002253 | 0.001090 | 0.000319 | 2.161 | 7.918 | 0.310 | 1.283 | 16.53% | 94.39% | 3.59% | 0.982 | 0 |
| 6 | cFMPE | fr3_5d | 1 | 2488 | 3.764 / 3.801 | 0.037 | 297 | no | 0.002209 | 0.001132 | 0.000342 | 2.139 | 7.907 | 0.311 | 1.277 | 16.85% | 94.33% | 3.67% | 0.982 | 0 |
| 6 | cFMPE | fr3_5d | 2 | 2529 | 3.758 / 3.813 | 0.055 | 298 | no | 0.002287 | 0.001145 | 0.000350 | 2.151 | 7.967 | 0.312 | 1.272 | 16.33% | 94.38% | 3.59% | 0.982 | 0 |
| 7 | FMPE α = 1 1M | fr3_6d | 0 | 2125 | 3.227 / 3.264 | 0.036 | 300 | no | 0.016363 | 0.006968 | 0.002975 | 3.111 | 9.345 | 0.736 | 2.490 | 5.31% | 89.93% | 7.09% | 0.993 | 0 |
| 7 | FMPE α = 1 1M | fr3_6d | 1 | 2383 | 3.228 / 3.257 | 0.029 | 299 | no | 0.016579 | 0.006777 | 0.002828 | 3.047 | 9.314 | 0.724 | 2.429 | 5.82% | 89.93% | 7.10% | 0.993 | 0 |
| 7 | FMPE α = 1 1M | fr3_6d | 2 | 2385 | 3.224 / 3.260 | 0.036 | 296 | no | 0.016442 | 0.006861 | 0.002811 | 3.040 | 9.147 | 0.728 | 2.436 | 5.61% | 90.17% | 7.02% | 0.993 | 0 |
| 8 | FMPE α = 1 1M | fr3_5d | 0 | 2060 | 4.522 / 4.542 | 0.020 | 300 | no | 0.002073 | 0.000977 | 0.000254 | 2.258 | 6.736 | 0.328 | 1.041 | 12.61% | 94.15% | 4.71% | 0.985 | 0 |
| 8 | FMPE α = 1 1M | fr3_5d | 1 | 2339 | 4.527 / 4.544 | 0.016 | 300 | no | 0.002105 | 0.000943 | 0.000263 | 2.292 | 6.946 | 0.334 | 1.078 | 12.40% | 93.92% | 4.80% | 0.985 | 0 |
| 8 | FMPE α = 1 1M | fr3_5d | 2 | 2347 | 4.519 / 4.544 | 0.025 | 296 | no | 0.002054 | 0.000950 | 0.000207 | 2.302 | 6.904 | 0.331 | 1.041 | 12.34% | 94.04% | 4.73% | 0.984 | 0 |

¹ pair 3, seed 2: lowest val loss at epoch 197, not 200 (last epoch 1.36e-04 above it, tolerance 0.0001); pair 5, seed 2: lowest val loss at epoch 295, not 300 (last epoch 1.85e-04 above it, tolerance 0.0001).

Two of the 16 new runs are flagged, both only just over the 10⁻⁴ tolerance (by 0.36 × 10⁻⁴ and
0.85 × 10⁻⁴); following the rule, they were flagged and not retrained, and they are kept in every table.
No loss became non-finite, no loss spike failed to recover, no sample was redrawn, and every new
`config.json` differs from its seed-0 one only in the seed, the data seed and the run name. The 16 new runs
trained for 36,396 s (10.1 h) in total. The new 1M runs took 2339–2385 s against 2060–2125 s for their
seed-0 runs in Part B, about 12% longer with the same settings and the GPU not
shared; the cause was not established. The first attempt at pair 5, seed 1 stopped at epoch 3 when the
session running it ended; it was set aside unfinished, not committed, and the seed was trained again from
the start. The table shows only the complete run.

### Table 16: seed summary (mean ± std over the three seeds)

Std is the sample standard deviation (ddof = 1). The Err_post range is max − min over the three seeds.

| pair | model | task | epochs | Err_post | Err_post range | > 5 × 10⁻⁴? | Err_post med. | Err_resim | pos. med. (range) | pos. p95 | rot. med. | rot. p95 | 1 mm/1° | 10 mm/5° | JLV | cov. | redr. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | FMPE α = 1 3M | fr3_6d | 300 | 0.012953 ± 0.000127 | 0.000251 | no | 0.005293 ± 0.000078 | 0.001180 ± 0.000010 | 2.438 ± 0.007 (0.014) | 6.798 ± 0.014 | 0.567 ± 0.003 | 1.720 ± 0.023 | 9.92% ± 0.08% | 94.01% ± 0.02% | 4.88% ± 0.01% | 0.995 ± 0.000 | 0 ± 0 |
| 2 | FMPE α = 1 3M | fr3_5d | 300 | 0.001665 ± 0.000032 | 0.000064 | no | 0.000762 ± 0.000032 | 0.000149 ± 0.000007 | 1.901 ± 0.018 (0.031) | 5.450 ± 0.091 | 0.277 ± 0.002 | 0.830 ± 0.016 | 18.00% ± 0.25% | 96.05% ± 0.10% | 3.38% ± 0.05% | 0.984 ± 0.001 | 0 ± 0 |
| 3 | FMPE α = 0 3M | fr3_6d | 200 | 0.018198 ± 0.000230 | 0.000450 | no | 0.008101 ± 0.000096 | 0.002931 ± 0.000045 | 4.085 ± 0.063 (0.120) | 11.906 ± 0.242 | 1.007 ± 0.020 | 3.184 ± 0.012 | 2.30% ± 0.08% | 87.20% ± 0.46% | 5.87% ± 0.05% | 0.991 ± 0.000 | 0 ± 0 |
| 4 | FMPE α = 0 3M | fr3_5d | 200 | 0.002080 ± 0.000039 | 0.000072 | no | 0.000926 ± 0.000009 | 0.000346 ± 0.000008 | 2.929 ± 0.044 (0.088) | 8.541 ± 0.072 | 0.447 ± 0.006 | 1.442 ± 0.004 | 7.02% ± 0.22% | 93.39% ± 0.08% | 4.22% ± 0.03% | 0.984 ± 0.001 | 0 ± 0 |
| 5 | cFMPE | fr3_6d | 300 | 0.018258 ± 0.000276 | 0.000487 | no | 0.009030 ± 0.000465 | 0.002321 ± 0.000064 | 3.010 ± 0.027 (0.053) | 11.339 ± 0.027 | 0.688 ± 0.003 | 2.763 ± 0.045 | 7.89% ± 0.09% | 89.50% ± 0.08% | 5.22% ± 0.07% | 0.987 ± 0.001 | 0 ± 0 |
| 6 | cFMPE | fr3_5d | 300 | 0.002249 ± 0.000039 | 0.000078 | no | 0.001122 ± 0.000029 | 0.000337 ± 0.000016 | 2.150 ± 0.011 (0.023) | 7.931 ± 0.032 | 0.311 ± 0.001 | 1.277 ± 0.005 | 16.57% ± 0.26% | 94.37% ± 0.03% | 3.62% ± 0.04% | 0.982 ± 0.000 | 0 ± 0 |
| 7 | FMPE α = 1 1M | fr3_6d | 300 | 0.016461 ± 0.000110 | 0.000217 | no | 0.006869 ± 0.000096 | 0.002871 ± 0.000090 | 3.066 ± 0.039 (0.071) | 9.269 ± 0.106 | 0.729 ± 0.007 | 2.452 ± 0.033 | 5.58% ± 0.26% | 90.01% ± 0.14% | 7.07% ± 0.04% | 0.993 ± 0.000 | 0 ± 0 |
| 8 | FMPE α = 1 1M | fr3_5d | 300 | 0.002077 ± 0.000026 | 0.000051 | no | 0.000957 ± 0.000018 | 0.000242 ± 0.000030 | 2.284 ± 0.023 (0.044) | 6.862 ± 0.111 | 0.331 ± 0.003 | 1.053 ± 0.021 | 12.45% ± 0.14% | 94.04% ± 0.12% | 4.75% ± 0.04% | 0.985 ± 0.001 | 0 ± 0 |

No Err_post range exceeds 5 × 10⁻⁴, the per-pose upper quartile of the oracle on fr3_6d (the column
"> 5 × 10⁻⁴?"). On fr3_6d the ranges are 2.2–4.9 × 10⁻⁴ (1.32%–2.67% of the mean), close to that number for
FMPE α = 0 and cFMPE; on fr3_5d they are 0.5–0.8 × 10⁻⁴ (2.45%–3.82% of the mean). All of them are larger
than the standard error of the oracle's 1000-pose mean (3.39 × 10⁻⁵ on fr3_6d, 1.50 × 10⁻⁵ on fr3_5d). The median position error moves by at most 0.120 mm between seeds
(FMPE α = 0 on fr3_6d). The full table is in `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_summary.csv`.

### Model comparisons against the seed spread

A difference counts as real only if it is larger than the larger of the two models' seed ranges (Table 16).
Differences are model A minus model B, in the three-seed means; each model is at its own chosen length
(FMPE α = 0 at 200 epochs, the others at 300).

| task | comparison (A vs B) | metric | A | B | A − B | relative to B | larger seed range | difference / range | real? |
|---|---|---|---|---|---|---|---|---|---|
| fr3_6d | FMPE α = 1 vs α = 0 (3M) | Err_post | 0.012953 | 0.018198 | −0.005246 | −28.8% | 0.000450 | 11.7× | yes |
| fr3_6d | FMPE α = 1 vs α = 0 (3M) | median pos. err. (mm) | 2.438 | 4.085 | −1.647 | −40.3% | 0.120 | 13.8× | yes |
| fr3_6d | FMPE α = 1: 3M vs 1M | Err_post | 0.012953 | 0.016461 | −0.003509 | −21.3% | 0.000251 | 14.0× | yes |
| fr3_6d | FMPE α = 1: 3M vs 1M | median pos. err. (mm) | 2.438 | 3.066 | −0.628 | −20.5% | 0.071 | 8.9× | yes |
| fr3_6d | FMPE α = 1 (3M) vs cFMPE | Err_post | 0.012953 | 0.018258 | −0.005305 | −29.1% | 0.000487 | 10.9× | yes |
| fr3_6d | FMPE α = 1 (3M) vs cFMPE | median pos. err. (mm) | 2.438 | 3.010 | −0.572 | −19.0% | 0.053 | 10.8× | yes |
| fr3_5d | FMPE α = 1 vs α = 0 (3M) | Err_post | 0.001665 | 0.002080 | −0.000415 | −19.9% | 0.000072 | 5.8× | yes |
| fr3_5d | FMPE α = 1 vs α = 0 (3M) | median pos. err. (mm) | 1.901 | 2.929 | −1.028 | −35.1% | 0.088 | 11.7× | yes |
| fr3_5d | FMPE α = 1: 3M vs 1M | Err_post | 0.001665 | 0.002077 | −0.000412 | −19.8% | 0.000064 | 6.5× | yes |
| fr3_5d | FMPE α = 1: 3M vs 1M | median pos. err. (mm) | 1.901 | 2.284 | −0.383 | −16.8% | 0.044 | 8.7× | yes |
| fr3_5d | FMPE α = 1 (3M) vs cFMPE | Err_post | 0.001665 | 0.002249 | −0.000584 | −26.0% | 0.000078 | 7.5× | yes |
| fr3_5d | FMPE α = 1 (3M) vs cFMPE | median pos. err. (mm) | 1.901 | 2.150 | −0.249 | −11.6% | 0.031 | 8.0× | yes |

All twelve comparisons pass: on both tasks and both metrics, FMPE α = 1 3M beats FMPE α = 0, the 1M and
cFMPE by more than the seed spread, by a factor of 5.8 to 14.0. The closest is FMPE α = 1 vs α = 0 on
fr3_5d, Err_post (0.000415 against a seed range of 0.000072). On fr3_5d two of the Err_post differences,
α = 1 vs α = 0 and 3M vs 1M (both about 4.1 × 10⁻⁴), are smaller than the per-pose oracle q3 of fr3_6d
(5 × 10⁻⁴) and above that of fr3_5d (2.41 × 10⁻⁴); they are about six times the seed range and about 27
times the standard error of the oracle's mean on fr3_5d (1.50 × 10⁻⁵). On fr3_6d the smallest Err_post
difference (3M vs 1M, 3.5 × 10⁻³) is about 100 times that standard error (3.39 × 10⁻⁵). These are
comparisons with the oracle's scoring noise only; the paired bootstrap over poses is left to the later
calibration and uncertainty task. The table is in
`metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_comparisons.csv`.

### Files

- `experiments/train_fmpe.py`, `experiments/train_conditional_fmpe.py`: `--data-seed` and `data_sha256` (C1).
- `experiments/check_fr3_partc_data_seed.py` and
  `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_c2_data_check.json`: the C2 check.
- `experiments/run_fr3_partc.py`: trains, checks and scores one pair (`run_fr3_partc.py N`); writes
  `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_pair{1..8}.json`.
- `experiments/fr3_partc_report.py`: writes
  `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partc_{data,seeds,summary,comparisons}.csv`.
- `experiments/runs/<seed-0 run minus _s0>_s{1,2}_d0/`, 16 runs: `config.json`, `log.csv`, `summary.json`
  and `model.pt` are committed for every one.
- `metrics/results/<task>_<run>_eulerx64.*` (FMPE) and `<task>_<run>_width1-1-1-1-1-1-1_eulerx64.*` (cFMPE):
  the test results of the 16 new runs.

## Part D: more capacity

**Answer, FMPE α = 1 on fr3_6d:** inconclusive, the 10M may need longer training. At 300 epochs it is −3.2% on test Err_post and −3.7% on median position error against the 3M three-seed mean, both beyond the 3M seed range but below the 5% and 10% thresholds, and its validation loss was still falling faster than the 3M's at the end.  
**Answer, FMPE α = 1 on fr3_5d:** not run; D3 runs only after a clear gain on fr3_6d.  
**Answer, cFMPE on fr3_6d:** no clear gain. Test Err_post is +1.5% (within the 3M seed range), median position error −4.3% (beyond the seed range, below 10%).  
**Answer, cFMPE on fr3_5d:** not run, for the same reason.

**Caveat.** The 3M is not converged at 300 epochs. Comparing 3M and 10M at the same 300 epochs measures capacity under one fixed training budget, not the best each size can reach. Each 10M result is one training seed (seed 0) on the data of the 3M seed 0; the 3M numbers are three-seed means from Part C.

**D0.** The Part C text now says that 5 × 10⁻⁴ is a per-pose oracle upper quartile (fr3_6d), not the uncertainty of a mean, and gives the standard error of the oracle's 1000-pose mean (3.39 × 10⁻⁵ on fr3_6d, 1.50 × 10⁻⁵ on fr3_5d, from `metrics/results/fr3_*_oracle.npz`). The seed-range verdicts and all measured values are unchanged; a paired bootstrap over poses is left to the later calibration and uncertainty task.

**Set-up.** Each 10M run is the 3M seed-0 run with `--param-budget 10000000`: `--alpha 1 --epochs 300 --seed 0 --data-seed 0 --device cuda` (FMPE) and the same for `train_conditional_fmpe.py` (cFMPE), every other setting copied from the 3M seed-0 `config.json`. The only config differences are the parameter budget, the derived width and parameter count, and the run name (plus `data_seed` and `data_sha256`, which the 3M configs predate). The training and validation data sha256 equal the 3M seed-0 hashes in Table 14 for both runs. Each run is scored on validation and test with Euler × 64, eval seed 0, `--redraw-nonfinite`, cFMPE at its nominal prior; every result carries the verified ground truth. The cosine schedule (the default) was used; no calibration was run. The 3M and 1M runs were only read. All times are RTX 3060 Laptop GPU times, with the GPU not shared.

### Table 17: timing check (3 epochs, fr3_6d)

Peak memory is what nvidia-smi reports for the whole GPU (polled every second), CUDA context and PyTorch cache included. The projection is epoch 1 + 299 × the mean of epochs 2–3. Stop conditions: projection above 4 h, or peak memory within 10% of the 6144 MiB.

| model | run | width | parameters | s/epoch (epochs 2–3) | epoch 1 (s) | peak GPU memory | projected 300 epochs | stop? |
|---|---|---|---|---|---|---|---|---|
| FMPE α = 1 | `fr3_6d_fmpe_p10000000_timing` | 909 | 9,998,098 | 19.50 | 19.64 | 989 MiB (16%) | 5,849 s (1.6 h) | no |
| cFMPE | `fr3_6d_cfmpe_p10000000_timing` | 908 | 9,982,559 | 19.47 | 19.48 | 1017 MiB (17%) | 5,841 s (1.6 h) | no |

Both sizes fit easily: about 1 GB of 6 GB, and a projected 1.6 h per 300-epoch run. The full runs took 5,839 s and 5,920 s, close to the projection.

### Table 18: capacity at 300 epochs

3M and 1M: mean ± std over the three Part C seeds (std with ddof = 1). 10M: seed 0 only, no std. Validation Err_post and median position error are from seed 0 of each size (the only seed scored on validation). Gap = final validation loss − final training loss. Lowest-val epoch: epoch of the lowest validation loss, per seed. FMPE and cFMPE losses are not comparable (cFMPE averages over its prior family). Change is 10M vs the 3M three-seed mean.

**(a) training and validation**

| model | task | size | parameters | train time (s) | final train loss | final val loss | gap | lowest-val epoch | val Err_post (s0) | val pos. med. mm (s0) |
|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α = 1 | fr3_6d | 1M | 993,723 | 2,298 ± 149 | 3.2262 ± 0.0021 | 3.2599 ± 0.0035 | 0.0337 ± 0.0042 | 300, 299, 296 | 0.015614 | 3.024 |
| FMPE α = 1 | fr3_6d | 3M | 2,997,335 | 2,566 ± 41 | 3.1450 ± 0.0014 | 3.1996 ± 0.0034 | 0.0546 ± 0.0046 | 300, 299, 299 | 0.012823 | 2.326 |
| FMPE α = 1 | fr3_6d | 10M | 9,998,098 | 5,839 | 3.1218 | 3.1850 | 0.0632 | 300 | 0.012161 | 2.310 |
| FMPE α = 1 | fr3_5d | 1M | 999,787 | 2,249 ± 164 | 4.5228 ± 0.0040 | 4.5435 ± 0.0010 | 0.0207 ± 0.0044 | 300, 300, 296 | 0.002044 | 2.209 |
| FMPE α = 1 | fr3_5d | 3M | 2,995,847 | 2,562 ± 30 | 4.4810 ± 0.0014 | 4.5104 ± 0.0030 | 0.0294 ± 0.0043 | 299, 300, 299 | 0.001761 | 1.833 |
| cFMPE | fr3_6d | 3M | 2,988,817 | 2,492 ± 20 | 2.3223 ± 0.0052 | 2.3703 ± 0.0045 | 0.0480 ± 0.0080 | 300, 299, 295 | 0.017116 | 2.825 |
| cFMPE | fr3_6d | 10M | 9,982,559 | 5,920 | 2.2866 | 2.3684 | 0.0818 | 298 | 0.017496 | 2.730 |
| cFMPE | fr3_5d | 3M | 2,999,319 | 2,490 ± 37 | 3.7593 ± 0.0040 | 3.8082 ± 0.0065 | 0.0489 ± 0.0102 | 300, 297, 298 | 0.002233 | 2.076 |

**(b) test (1000 poses)**

| model | task | size | Err_post | Err_post med. | Err_resim | pos. med. mm | pos. p95 mm | rot. med. ° | rot. p95 ° | 1 mm/1° | 10 mm/5° | JLV | cov. | redr. | Δ Err_post vs 3M | Δ pos. vs 3M | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α = 1 | fr3_6d | 1M | 0.016461 ± 0.000110 | 0.006869 ± 0.000096 | 0.002871 ± 0.000090 | 3.066 ± 0.039 | 9.269 ± 0.106 | 0.729 ± 0.007 | 2.452 ± 0.033 | 5.58% ± 0.26% | 90.01% ± 0.14% | 7.07% ± 0.04% | 0.993 ± 0.000 | 0 ± 0 |  |  |  |
| FMPE α = 1 | fr3_6d | 3M | 0.012953 ± 0.000127 | 0.005293 ± 0.000078 | 0.001180 ± 0.000010 | 2.438 ± 0.007 | 6.798 ± 0.014 | 0.567 ± 0.003 | 1.720 ± 0.023 | 9.92% ± 0.08% | 94.01% ± 0.02% | 4.88% ± 0.01% | 0.995 ± 0.000 | 0 ± 0 |  |  |  |
| FMPE α = 1 | fr3_6d | 10M | 0.012533 | 0.005096 | 0.001086 | 2.348 | 6.466 | 0.558 | 1.628 | 10.85% | 95.10% | 3.99% | 0.995 | 0 | −3.2% (−0.000420) | −3.7% (−0.090 mm) | inconclusive: 10M may need longer training |
| FMPE α = 1 | fr3_5d | 1M | 0.002077 ± 0.000026 | 0.000957 ± 0.000018 | 0.000242 ± 0.000030 | 2.284 ± 0.023 | 6.862 ± 0.111 | 0.331 ± 0.003 | 1.053 ± 0.021 | 12.45% ± 0.14% | 94.04% ± 0.12% | 4.75% ± 0.04% | 0.985 ± 0.001 | 0 ± 0 |  |  |  |
| FMPE α = 1 | fr3_5d | 3M | 0.001665 ± 0.000032 | 0.000762 ± 0.000032 | 0.000149 ± 0.000007 | 1.901 ± 0.018 | 5.450 ± 0.091 | 0.277 ± 0.002 | 0.830 ± 0.016 | 18.00% ± 0.25% | 96.05% ± 0.10% | 3.38% ± 0.05% | 0.984 ± 0.001 | 0 ± 0 |  |  |  |
| cFMPE | fr3_6d | 3M | 0.018258 ± 0.000276 | 0.009030 ± 0.000465 | 0.002321 ± 0.000064 | 3.010 ± 0.027 | 11.339 ± 0.027 | 0.688 ± 0.003 | 2.763 ± 0.045 | 7.89% ± 0.09% | 89.50% ± 0.08% | 5.22% ± 0.07% | 0.987 ± 0.001 | 0 ± 0 |  |  |  |
| cFMPE | fr3_6d | 10M | 0.018539 | 0.009145 | 0.002240 | 2.880 | 10.623 | 0.658 | 2.599 | 8.91% | 90.92% | 4.45% | 0.988 | 0 | +1.5% (+0.000281) | −4.3% (−0.130 mm) | no clear gain |
| cFMPE | fr3_5d | 3M | 0.002249 ± 0.000039 | 0.001122 ± 0.000029 | 0.000337 ± 0.000016 | 2.150 ± 0.011 | 7.931 ± 0.032 | 0.311 ± 0.001 | 1.277 ± 0.005 | 16.57% ± 0.26% | 94.37% ± 0.03% | 3.62% ± 0.04% | 0.982 ± 0.000 | 0 ± 0 |  |  |  |

### Verdicts

Rules: a clear gain needs Err_post down ≥ 5% or median position error down ≥ 10%, neither worse by more than that, and the difference larger than the 3M seed range. Overfitting: lowest validation loss not at the last epoch beyond 1 × 10⁻⁴, or 10M worse than 3M beyond the seed range. Inconclusive: neither, but the 10M validation-loss slope (log loss against log epoch, epochs 181–300) is steeper than the 3M seed 0's.

| model | task | Δ Err_post | 3M Err_post range | beyond? | Δ pos. (mm) | 3M pos. range (mm) | beyond? | lowest-val epoch (last − lowest) | val slope 10M | val slope 3M s0 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α = 1 | fr3_6d | −0.000420 (−3.2%) | 0.000251 | yes | −0.090 (−3.7%) | 0.014 | yes | 300 (0) | −0.1278 | −0.1205 | inconclusive: 10M may need longer training |
| cFMPE | fr3_6d | +0.000281 (+1.5%) | 0.000487 | no | −0.130 (−4.3%) | 0.053 | yes | 298 (1.8 × 10⁻⁵) | −0.1672 | −0.1722 | no clear gain |

**FMPE α = 1, fr3_6d: inconclusive, 10M may need longer training.** The 10M is better than the 3M on both metrics by more than the 3M seed range (Err_post by 4.20 × 10⁻⁴, 1.7× the range; position by 0.090 mm, 6.4× the range), but by 3.2% and 3.7%, below the 5% and 10% thresholds. It shows no overfitting: its lowest validation loss is at epoch 300, and its validation loss ends lower than the 3M three-seed mean (3.1850 vs 3.1996). Its validation-loss slope over the last 40% of epochs is −0.1278 against −0.1205 for the 3M seed 0, so the rule gives "inconclusive". Nothing longer was trained. The improvement is a single seed: the 3M seeds differ by up to 2.51 × 10⁻⁴, so the 10M's seed spread is unknown.

**cFMPE, fr3_6d: no clear gain.** Test Err_post is 2.81 × 10⁻⁴ higher than the 3M mean (1.5%), within the 3M seed range (4.87 × 10⁻⁴), so it is neither better nor worse beyond the seed range. The median position error is 0.130 mm lower (4.3%), beyond the seed range (0.053 mm) but below 10%. Its lowest validation loss is at epoch 298, 1.8 × 10⁻⁵ below the last epoch (within the 1 × 10⁻⁴ tolerance), and its validation slope (−0.1672) is flatter than the 3M seed 0's (−0.1722). The 10M's validation Err_post (seed 0) is 0.017496 against 0.017116 for the 3M seed 0, also slightly higher.

**Train–validation gap.** The gap grows with size: FMPE α = 1 fr3_6d 0.034 (1M) → 0.055 (3M) → 0.063 (10M); cFMPE fr3_6d 0.048 (3M) → 0.082 (10M). In both 10M runs the training loss falls further than the validation loss: the FMPE validation loss is still lower than the 3M's, the cFMPE one about the same (2.3684 vs 2.3703, 3M three-seed mean). No loss was non-finite and no sample was redrawn. The cFMPE 10M training loss rose once by 0.345 at epoch 17 (visible in Figure D3) and recovered the next epochs; the FMPE 10M's largest training-loss rise was 0.019 (epoch 171). Neither run is flagged.

### FMPE α = 1 vs cFMPE at 10M (fr3_6d, test)

Only test metrics are compared; the two losses measure different things. At 3M both are three-seed means, at 10M single seeds.

| size | metric | FMPE α = 1 | cFMPE | FMPE − cFMPE | relative to cFMPE | FMPE ahead? |
|---|---|---|---|---|---|---|
| 3M | Err_post | 0.012953 | 0.018258 | −0.005305 | −29.1% | yes |
| 3M | median pos. err. (mm) | 2.438 | 3.010 | −0.572 | −19.0% | yes |
| 10M | Err_post | 0.012533 | 0.018539 | −0.006006 | −32.4% | yes |
| 10M | median pos. err. (mm) | 2.348 | 2.880 | −0.532 | −18.5% | yes |

The 3M ranking holds at 10M: FMPE α = 1 is ahead of cFMPE by 32.4% on Err_post and 18.5% on median position error (at 3M: 29.1% and 19.0%). The 10M margin is larger than either 3M seed range by a wide factor, but each 10M number is one seed. fr3_5d has no 10M runs, so it is compared only at 3M (Part C).

### Figures

**Figure D1, model size at 300 epochs.** `experiments/figures/fmpe/model_size/partd_size_trend_e300.{png,svg}`. To read it: each coloured line is one model on one task at 300 epochs; follow it left to right to see how the test error changes with the parameter count (both axes log scale). Filled markers are three-seed means, with min–max bars (mostly smaller than the marker); a star is a single-seed 10M run, joined by a dotted line. The grey lines with open markers are the committed 50-epoch FMPE α = 1 size trend (300k / 1M / 3M, seed 0, re-scored on the verified test ground truth). Left: test Err_post; right: test median position error.

![Model size at 300 epochs](../../experiments/figures/fmpe/model_size/partd_size_trend_e300.png)

At 50 epochs each size step gave a large gain; at 300 epochs 1M → 3M still does, but 3M → 10M flattens for FMPE α = 1 and is flat (Err_post) or slightly down (position) for cFMPE. The cFMPE line stays above the FMPE one at both sizes.

**Figure D2, learning curves, FMPE α = 1 3M vs 10M, fr3_6d.** `experiments/figures/fmpe/learning_curves/partd_learning_curves_fr3_6d_fmpe_3m_vs_10m.{png,svg}`. To read it: blue is the 3M seed 0, orange dashed the 10M seed 0, on the same training data. Top: validation loss; middle: training loss (both log-log); bottom: the cosine learning rate. The grey band is the slope window (epochs 181–300).

![FMPE 3M vs 10M learning curves](../../experiments/figures/fmpe/learning_curves/partd_learning_curves_fr3_6d_fmpe_3m_vs_10m.png)

The two curves lie on top of each other for the whole run; the 10M ends slightly lower on both losses. The extra capacity barely changes the loss under this budget.

**Figure D3, learning curves, cFMPE 3M vs 10M, fr3_6d.** `experiments/figures/fmpe/learning_curves/partd_learning_curves_fr3_6d_cfmpe_3m_vs_10m.{png,svg}`. Same layout as Figure D2. The cFMPE losses are over its prior family and are not comparable with Figure D2.

![cFMPE 3M vs 10M learning curves](../../experiments/figures/fmpe/learning_curves/partd_learning_curves_fr3_6d_cfmpe_3m_vs_10m.png)

The validation curves coincide; the 10M training loss ends lower, which is the larger gap in Table 18. The one-epoch spike in the 10M training loss near epoch 17 recovers at once.

### Notes

- The committed 50-epoch 300k results (`fr3_*_fr3_*_fmpe_p300000_s0_eulerx64.json`) carry no ground-truth hash. For Figure D1 both runs were re-scored on test under new names (`..._p300000_s0_gtcheck_eulerx64`), with Euler × 64, eval seed 0 and `--redraw-nonfinite`; both carry the verified hash. The originals are unchanged.
- The 3-epoch timing runs (`experiments/runs/fr3_6d_{fmpe,cfmpe}_p10000000_timing/`) are not committed.

### Files

- `experiments/check_fr3_partd_timing.py`: the timing check (`fmpe` or `cfmpe`); writes `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partd_timing{,_cfmpe}.json`.
- `experiments/run_fr3_partd.py`: trains, checks and scores one 10M run (`run_fr3_partd.py fr3_6d [--method cfmpe]`); writes `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partd_{,cfmpe_}fr3_6d.json`.
- `experiments/fr3_partd_report.py`: writes `metrics/analysis/fr3_shared_ground_truth_convergence_seeds_partd_{timing,capacity,verdict,methods}.csv` and, with `--figures`, Figures D1–D3.
- `experiments/runs/fr3_6d_{fmpe,cfmpe}_p10000000_e300_s0/`: `config.json`, `log.csv`, `summary.json`, `model.pt`.
- `metrics/results/fr3_6d_fr3_6d_fmpe_p10000000_e300_s0_eulerx64{,_val}.*`, `metrics/results/fr3_6d_fr3_6d_cfmpe_p10000000_e300_s0_width1-1-1-1-1-1-1_eulerx64{,_val}.*`, `metrics/results/fr3_*_fr3_*_fmpe_p300000_s0_gtcheck_eulerx64.*`.
