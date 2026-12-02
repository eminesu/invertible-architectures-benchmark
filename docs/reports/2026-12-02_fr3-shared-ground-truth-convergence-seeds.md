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
