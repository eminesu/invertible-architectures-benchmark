## Part 3d, validation: beyond the Part 3c refinement, FMPE seed 0, evaluation seed 0

Reference: the Part 3c choice (Euler × 64, DLS with the chosen steps and λ). Differences are variant − reference, per pose, mean ± standard error (better/worse: beyond 2 standard errors). Times are per 10⁶ samples.

### FMPE α=1 3M, fr3_6d, seed 0

fr3_6d_fmpe_e300_s0: raw vs fr3_6d_fr3_6d_fmpe_e300_s0_t2_midpointx32_val: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0

| variant | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | refinement s per 10⁶ | Δ Err_post | tie rule (5 × 10⁻⁴) | Δ success 1 mm/1° | Δ success 10 mm/5° |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Euler × 64, raw | 0.01316 | 7.416e-04 | 2.332 | 6.605 | 0.542 | 0.1054 | 0.9464 | 0.04338 | 0.9855 | 0 | +0.00143 ± 0.00015 (worse) | worse | -0.863 ± 0.0047 (worse) | -0.0389 ± 0.0024 (worse) |
| Euler × 64 + DLS 10 (reference) | 0.01173 | 6.850e-04 | 2.238e-13 | 0.05639 | 3.930e-14 | 0.9681 | 0.9853 | 0 | 0.9878 | 15.48 | – | – | – | – |
| midpoint × 32, raw | 0.01294 | 6.698e-04 | 2.985 | 7.867 | 0.6674 | 0.0561 | 0.9356 | 0.04794 | 0.9863 | 0 | +0.00122 ± 0.00016 (worse) | worse | -0.912 ± 0.0032 (worse) | -0.0497 ± 0.0029 (worse) |
| midpoint × 32 + DLS 10 | 0.01148 | 7.109e-04 | 2.255e-13 | 0.06148 | 4.425e-14 | 0.9674 | 0.9853 | 0 | 0.9886 | 17.61 | -0.000243 ± 5e-05 (better) | tie | -0.0007 ± 0.00015 (worse) | +2e-05 ± 9.6e-05 (no difference) |
| Euler × 64 + DLS 30 | 0.01157 | 5.404e-04 | 1.249e-13 | 0.01508 | 1.910e-14 | 0.9738 | 0.9881 | 0 | 0.9883 | 49.02 | -0.00016 ± 5.3e-05 (better) | tie | +0.00571 ± 0.00046 (better) | +0.00279 ± 0.0003 (better) |
| Euler × 64 + LM 10 | 0.01151 | 2.914e-04 | 1.110e-13 | 3.140e-13 | 1.866e-14 | 0.9883 | 0.9959 | 0 | 0.989 | 18.14 | -0.00022 ± 0.00011 (better) | tie | +0.0202 ± 0.0016 (better) | +0.0106 ± 0.0013 (better) |
| Euler × 64 + LM 30 | 0.01121 | 2.715e-04 | 7.972e-14 | 2.289e-13 | 1.831e-14 | 0.9909 | 0.9962 | 0 | 0.9895 | 47.95 | -0.000519 ± 0.00025 (better) | better | +0.0228 ± 0.0019 (better) | +0.0109 ± 0.0013 (better) |

LM 30 − DLS 30, paired: success 1 mm/1° +0.0171 ± 0.0018 (better), Err_post -0.00036 ± 0.00022 (no difference)

Diagnosis (200000 samples): 6383 miss 1 mm/1° after DLS 10 (3.19 %). LM 30 fixes 4560 of them and loses 2 the DLS had.

| class | samples | % of misses | % of all samples | fixed by LM 30 |
|---|---|---|---|---|
| needs more steps | 1179 | 18.5 | 0.59 | 1156 |
| solution beyond a limit (5177 end outside the limits) | 5177 | 81.1 | 2.59 | 3402 |
| stuck at a limit | 0 | 0.0 | 0.00 | 0 |
| stuck elsewhere | 27 | 0.4 | 0.01 | 2 |

- smallest singular value of J_w: misses median 0.455 (< 0.01: 0.4 %), successes median 0.432 (< 0.01: 0.8 %)
- raw sample within 10 mm/5°: misses 82.9 %, successes 99.0 %; inside the limits: misses 9.8 %, successes 98.5 %
- misses at a limit, per joint: joint 1 1013 lower / 917 upper, joint 2 831 lower / 518 upper, joint 3 374 lower / 432 upper, joint 4 375 lower / 25 upper, joint 5 282 lower / 291 upper, joint 6 758 lower / 375 upper, joint 7 506 lower / 672 upper
- misses spread over 181 of 200 poses (largest share in one pose 24.5 %)

### FMPE α=1 3M, fr3_5d, seed 0

fr3_5d_fmpe_e300_s0: raw vs fr3_5d_fr3_5d_fmpe_e300_s0_t2_midpointx32_val: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0

| variant | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | refinement s per 10⁶ | Δ Err_post | tie rule (5 × 10⁻⁴) | Δ success 1 mm/1° | Δ success 10 mm/5° |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Euler × 64, raw | 0.001753 | 1.504e-04 | 1.837 | 5.176 | 0.2727 | 0.1915 | 0.9644 | 0.03152 | 0.9765 | 0 | +4.17e-05 ± 7.2e-06 (worse) | tie | -0.787 ± 0.0061 (worse) | -0.0268 ± 0.0019 (worse) |
| Euler × 64 + DLS 10 (reference) | 0.001712 | 1.323e-04 | 1.755e-13 | 0.01823 | 2.157e-14 | 0.9788 | 0.9911 | 0 | 0.9765 | 15.18 | – | – | – | – |
| midpoint × 32, raw | 0.001681 | 1.375e-04 | 2.342 | 6.254 | 0.3421 | 0.1093 | 0.9566 | 0.03848 | 0.9778 | 0 | -3.03e-05 ± 1.4e-05 (better) | tie | -0.869 ± 0.0038 (worse) | -0.0346 ± 0.0021 (worse) |
| midpoint × 32 + DLS 10 | 0.001638 | 1.287e-04 | 1.777e-13 | 0.02006 | 2.204e-14 | 0.9782 | 0.9913 | 0 | 0.978 | 16.08 | -7.35e-05 ± 1.2e-05 (better) | tie | -0.00059 ± 0.00015 (worse) | +0.00011 ± 0.00011 (no difference) |
| Euler × 64 + DLS 30 | 0.001693 | 1.117e-04 | 1.241e-13 | 0.00233 | 1.422e-14 | 0.9824 | 0.993 | 0 | 0.9766 | 43.3 | -1.9e-05 ± 5.6e-06 (better) | tie | +0.00366 ± 0.00034 (better) | +0.00188 ± 0.0002 (better) |
| Euler × 64 + LM 10 | 0.001681 | 1.747e-04 | 1.110e-13 | 2.498e-13 | 1.425e-14 | 0.994 | 0.9975 | 0 | 0.9768 | 16.59 | -3.03e-05 ± 8.3e-06 (better) | tie | +0.0152 ± 0.0015 (better) | +0.00631 ± 0.00086 (better) |
| Euler × 64 + LM 30 | 0.001636 | 1.587e-04 | 7.850e-14 | 2.238e-13 | 1.422e-14 | 0.9958 | 0.9977 | 0 | 0.9768 | 44.69 | -7.54e-05 ± 2.2e-05 (better) | tie | +0.017 ± 0.0018 (better) | +0.00652 ± 0.00088 (better) |

LM 30 − DLS 30, paired: success 1 mm/1° +0.0133 ± 0.0017 (better), Err_post -5.64e-05 ± 1.7e-05 (better)

Diagnosis (200000 samples): 4246 miss 1 mm/1° after DLS 10 (2.12 %). LM 30 fixes 3398 of them and loses 2 the DLS had.

| class | samples | % of misses | % of all samples | fixed by LM 30 |
|---|---|---|---|---|
| needs more steps | 757 | 17.8 | 0.38 | 751 |
| solution beyond a limit (3484 end outside the limits) | 3485 | 82.1 | 1.74 | 2647 |
| stuck at a limit | 0 | 0.0 | 0.00 | 0 |
| stuck elsewhere | 4 | 0.1 | 0.00 | 0 |

- smallest singular value of J_w: misses median 0.488 (< 0.01: 0.4 %), successes median 0.497 (< 0.01: 0.9 %)
- raw sample within 10 mm/5°: misses 84.0 %, successes 99.6 %; inside the limits: misses 8.5 %, successes 98.8 %
- misses at a limit, per joint: joint 1 746 lower / 621 upper, joint 2 619 lower / 400 upper, joint 3 289 lower / 292 upper, joint 4 341 lower / 11 upper, joint 5 210 lower / 282 upper, joint 6 666 lower / 344 upper
- misses spread over 177 of 200 poses (largest share in one pose 22.9 %)

**Rules (written before the runs)**, result written to fr3_task2_part3d_selection.json:

| task | midpoint × 32 + DLS | tie rule | DLS 30 | LM 30 | to test |
|---|---|---|---|---|---|
| fr3_6d | does not pass | tie | passes | passes | LM 30 |
| fr3_5d | does not pass | tie | passes | passes | LM 30 |
