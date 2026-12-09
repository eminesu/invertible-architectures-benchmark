## Part 3d, test: the refinement chosen on validation, euler:64, evaluation seed 0

Each model's variants score the same samples: the raw samples of its Part 3c test result (checked per pose, not rescored). Differences are per pose, mean ± standard error (better/worse: beyond 2 standard errors). Times are per 10⁶ samples.

### fr3_6d: LM 30 against the Part 3c DLS 10 (λ = 0.1)

- fr3_6d_fmpe_e300_s0: raw vs fr3_6d_fr3_6d_fmpe_e300_s0_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0
- fr3_6d_fmpe_e300_s1_d0: raw vs fr3_6d_fr3_6d_fmpe_e300_s1_d0_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0
- fr3_6d_fmpe_e300_s2_d0: raw vs fr3_6d_fr3_6d_fmpe_e300_s2_d0_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0
- fr3_6d_cfmpe_e300_s0: raw vs fr3_6d_fr3_6d_cfmpe_e300_s0_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +1.4e-17
- fr3_6d_fmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_fmpe_e300_s0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +1.4e-17
- fr3_6d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° -1.4e-17
- fr3_6d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0
- fr3_6d_cfmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_cfmpe_e300_s0_ft20e_lr0.0001_fresh_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0

| model | seed | checkpoint | variant | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | refinement s per 10⁶ | total s per 10⁶ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | raw | 0.01319 | 0.001164 | 2.443 | 6.822 | 0.5689 | 1.715 | 0.09892 | 0.9406 | 0.04845 | 0.9859 | 0 | 299 |
| FMPE α=1 3M | 0 | Task 1 | DLS 10 | 0.01166 | 7.852e-04 | 2.247e-13 | 0.09851 | 3.988e-14 | 0.1928 | 0.9637 | 0.9836 | 0 | 0.9893 | 14.99 | 314 |
| FMPE α=1 3M | 0 | Task 1 | LM 30 | 0.01111 | 2.866e-04 | 8.040e-14 | 2.355e-13 | 1.855e-14 | 5.643e-14 | 0.99 | 0.9962 | 0 | 0.9902 | 47.5 | 350.5 |
| FMPE α=1 3M | 1 | Task 1 | raw | 0.01303 | 0.001155 | 2.425 | 6.795 | 0.5629 | 1.7 | 0.09962 | 0.9404 | 0.04855 | 0.9858 | 0 | 299.6 |
| FMPE α=1 3M | 1 | Task 1 | DLS 10 | 0.0116 | 7.395e-04 | 2.242e-13 | 0.09044 | 3.995e-14 | 0.1814 | 0.9645 | 0.9842 | 0 | 0.9892 | 15.1 | 314.7 |
| FMPE α=1 3M | 1 | Task 1 | LM 30 | 0.01114 | 2.707e-04 | 7.972e-14 | 2.326e-13 | 1.855e-14 | 5.607e-14 | 0.99 | 0.9963 | 0 | 0.9902 | 47.54 | 346.6 |
| FMPE α=1 3M | 2 | Task 1 | raw | 0.01291 | 0.00116 | 2.438 | 6.768 | 0.5683 | 1.737 | 0.09924 | 0.9406 | 0.04836 | 0.986 | 0 | 298.3 |
| FMPE α=1 3M | 2 | Task 1 | DLS 10 | 0.0114 | 7.511e-04 | 2.243e-13 | 0.09918 | 4.043e-14 | 0.1937 | 0.9638 | 0.9838 | 0 | 0.9894 | 14.98 | 313.3 |
| FMPE α=1 3M | 2 | Task 1 | LM 30 | 0.01089 | 2.769e-04 | 8.092e-14 | 2.348e-13 | 1.855e-14 | 5.594e-14 | 0.9899 | 0.9962 | 0 | 0.9903 | 47.12 | 346.2 |
| cFMPE 3M | 0 | Task 1 | raw | 0.01824 | 0.002374 | 3.035 | 11.31 | 0.6888 | 2.761 | 0.07894 | 0.8945 | 0.05311 | 0.9751 | 0 | 313.3 |
| cFMPE 3M | 0 | Task 1 | DLS 10 | 0.01594 | 0.001341 | 2.289e-13 | 0.1946 | 5.283e-14 | 0.3113 | 0.9575 | 0.9793 | 0 | 0.9847 | 14.98 | 328.3 |
| cFMPE 3M | 0 | Task 1 | LM 30 | 0.01553 | 5.346e-04 | 8.327e-14 | 2.483e-13 | 1.855e-14 | 6.664e-14 | 0.9865 | 0.9941 | 0 | 0.9859 | 47.02 | 360.1 |
| FMPE α=1 3M | 0 | Part 3b | raw | 0.01229 | 0.001402 | 2.414 | 6.78 | 0.5636 | 1.767 | 0.1013 | 0.9359 | 0.05315 | 0.9873 | 0 | 297.8 |
| FMPE α=1 3M | 0 | Part 3b | DLS 10 | 0.01079 | 9.513e-04 | 2.276e-13 | 0.134 | 4.135e-14 | 0.241 | 0.9604 | 0.9815 | 0 | 0.9905 | 14.89 | 312.7 |
| FMPE α=1 3M | 0 | Part 3b | LM 30 | 0.01027 | 3.780e-04 | 8.122e-14 | 2.371e-13 | 1.856e-14 | 5.921e-14 | 0.9885 | 0.9954 | 0 | 0.9913 | 47.2 | 345.6 |
| FMPE α=1 3M | 1 | Part 3b | raw | 0.01207 | 0.001394 | 2.386 | 6.767 | 0.5599 | 1.739 | 0.1034 | 0.9357 | 0.05353 | 0.9871 | 0 | 297.8 |
| FMPE α=1 3M | 1 | Part 3b | DLS 10 | 0.01065 | 9.142e-04 | 2.276e-13 | 0.1248 | 4.177e-14 | 0.2308 | 0.9609 | 0.9819 | 0 | 0.9904 | 14.84 | 312.6 |
| FMPE α=1 3M | 1 | Part 3b | LM 30 | 0.0102 | 3.500e-04 | 8.122e-14 | 2.355e-13 | 1.857e-14 | 5.883e-14 | 0.9885 | 0.9955 | 0 | 0.9912 | 46.98 | 345.1 |
| FMPE α=1 3M | 2 | Part 3b | raw | 0.01215 | 0.001464 | 2.4 | 6.768 | 0.5639 | 1.779 | 0.1035 | 0.9352 | 0.05368 | 0.9873 | 0 | 297.6 |
| FMPE α=1 3M | 2 | Part 3b | DLS 10 | 0.01067 | 9.864e-04 | 2.289e-13 | 0.141 | 4.237e-14 | 0.2492 | 0.9599 | 0.9815 | 0 | 0.9905 | 14.8 | 312.4 |
| FMPE α=1 3M | 2 | Part 3b | LM 30 | 0.01017 | 3.684e-04 | 8.218e-14 | 2.371e-13 | 1.855e-14 | 5.967e-14 | 0.9882 | 0.9954 | 0 | 0.9914 | 47.13 | 344.9 |
| cFMPE 3M | 0 | Part 3b | raw | 0.01679 | 0.002876 | 2.985 | 11.56 | 0.6873 | 2.869 | 0.08216 | 0.8862 | 0.06244 | 0.9785 | 0 | 313.9 |
| cFMPE 3M | 0 | Part 3b | DLS 10 | 0.01454 | 0.001773 | 2.293e-13 | 0.3587 | 5.943e-14 | 0.467 | 0.9506 | 0.975 | 0 | 0.9877 | 15.03 | 328.9 |
| cFMPE 3M | 0 | Part 3b | LM 30 | 0.01416 | 6.888e-04 | 8.327e-14 | 2.544e-13 | 1.858e-14 | 7.990e-14 | 0.9835 | 0.9926 | 0 | 0.989 | 47.23 | 360.7 |

LM 30 − DLS 10, paired per pose:

| model | seed | checkpoint | Δ Err_post | Δ Err_resim | Δ median pos. (mm) | Δ median rot./axis (°) | Δ success 1 mm/1° | Δ success 10 mm/5° | Δ joint-limit viol. | Δ coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | -0.000557 ± 0.00018 (better) | -0.000499 ± 5.3e-05 (better) | -0.000981 ± 0.00022 (better) | -0.00182 ± 0.0004 (better) | +0.0262 ± 0.0012 (better) | +0.0126 ± 0.00068 (better) | +0 ± 0 (no difference) | +0.000858 ± 0.00031 (better) |
| FMPE α=1 3M | 1 | Task 1 | -0.00046 ± 0.00018 (better) | -0.000469 ± 4.4e-05 (better) | -0.000966 ± 0.00023 (better) | -0.00171 ± 0.00037 (better) | +0.0255 ± 0.0012 (better) | +0.0121 ± 0.00068 (better) | +0 ± 0 (no difference) | +0.000984 ± 0.00035 (better) |
| FMPE α=1 3M | 2 | Task 1 | -0.000507 ± 0.00019 (better) | -0.000474 ± 4.6e-05 (better) | -0.00102 ± 0.00025 (better) | -0.00174 ± 0.00039 (better) | +0.0261 ± 0.0012 (better) | +0.0124 ± 0.00068 (better) | +0 ± 0 (no difference) | +0.000837 ± 0.0003 (better) |
| cFMPE 3M | 0 | Task 1 | -0.000415 ± 0.00022 (no difference) | -0.000807 ± 7.9e-05 (better) | -0.00121 ± 0.00026 (better) | -0.00223 ± 0.00044 (better) | +0.029 ± 0.0013 (better) | +0.0148 ± 0.00078 (better) | +0 ± 0 (no difference) | +0.00118 ± 0.00029 (better) |
| FMPE α=1 3M | 0 | Part 3b | -0.000523 ± 0.00019 (better) | -0.000573 ± 5.7e-05 (better) | -0.000961 ± 0.0002 (better) | -0.00179 ± 0.00037 (better) | +0.0281 ± 0.0012 (better) | +0.0138 ± 0.00073 (better) | +0 ± 0 (no difference) | +0.000834 ± 0.00037 (better) |
| FMPE α=1 3M | 1 | Part 3b | -0.000453 ± 0.00018 (better) | -0.000564 ± 4.7e-05 (better) | -0.000945 ± 0.00021 (better) | -0.00171 ± 0.00036 (better) | +0.0276 ± 0.0012 (better) | +0.0136 ± 0.00071 (better) | +0 ± 0 (no difference) | +0.000802 ± 0.00028 (better) |
| FMPE α=1 3M | 2 | Part 3b | -0.000501 ± 0.00019 (better) | -0.000618 ± 5.8e-05 (better) | -0.0011 ± 0.00027 (better) | -0.00189 ± 0.00043 (better) | +0.0284 ± 0.0013 (better) | +0.014 ± 0.00074 (better) | +0 ± 0 (no difference) | +0.000877 ± 0.00035 (better) |
| cFMPE 3M | 0 | Part 3b | -0.000381 ± 0.00022 (no difference) | -0.00108 ± 0.00011 (better) | -0.00152 ± 0.00039 (better) | -0.00241 ± 0.00043 (better) | +0.033 ± 0.0015 (better) | +0.0176 ± 0.0009 (better) | +0 ± 0 (no difference) | +0.00128 ± 0.00038 (better) |

Part 3b fine-tune − its Task 1 checkpoint, each with the same refinement (paired per pose):

| model | seed | DLS 10: Δ success 1 mm/1° | DLS 10: Δ success 10 mm/5° | DLS 10: Δ Err_post | LM 30: Δ success 1 mm/1° | LM 30: Δ success 10 mm/5° | LM 30: Δ Err_post |
|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | -0.00334 ± 0.00023 (worse) | -0.00207 ± 0.00018 (worse) | -0.000869 ± 0.00011 (better) | -0.00146 ± 0.00013 (worse) | -0.000817 ± 8.7e-05 (worse) | -0.000835 ± 0.00012 (better) |
| FMPE α=1 3M | 1 | -0.00362 ± 0.00024 (worse) | -0.00226 ± 0.00016 (worse) | -0.000949 ± 0.00012 (better) | -0.00151 ± 0.00013 (worse) | -0.000773 ± 9.1e-05 (worse) | -0.000942 ± 0.00013 (better) |
| FMPE α=1 3M | 2 | -0.0039 ± 0.00024 (worse) | -0.00237 ± 0.00017 (worse) | -0.000731 ± 0.00012 (better) | -0.00163 ± 0.00015 (worse) | -0.000788 ± 9e-05 (worse) | -0.000725 ± 0.00014 (better) |
| cFMPE 3M | 0 | -0.00696 ± 0.00041 (worse) | -0.00436 ± 0.00029 (worse) | -0.0014 ± 0.0002 (better) | -0.00297 ± 0.00023 (worse) | -0.00153 ± 0.00013 (worse) | -0.00137 ± 0.00021 (better) |

FMPE α=1 3M, fr3_6d: mean ± standard deviation over the 3 seeds

| checkpoint | variant | Err_post | success 1 mm/1° | success 10 mm/5° | coverage | refinement s per 10⁶ |
|---|---|---|---|---|---|---|
| Task 1 | raw | 0.01304 ± 0.00014 | 0.09926 ± 0.00035 | 0.9405 ± 8.6e-05 | 0.9859 ± 0.0001 | 0 ± 0 |
| Task 1 | DLS 10 | 0.01155 ± 0.00014 | 0.964 ± 0.00045 | 0.9839 ± 0.00028 | 0.9893 ± 0.00012 | 15.02 ± 0.067 |
| Task 1 | LM 30 | 0.01105 ± 0.00014 | 0.99 ± 8.4e-05 | 0.9962 ± 4.2e-05 | 0.9902 ± 6e-05 | 47.39 ± 0.23 |
| Part 3b | raw | 0.01217 ± 0.00011 | 0.1027 ± 0.0012 | 0.9356 ± 0.00036 | 0.9872 ± 0.00013 | 0 ± 0 |
| Part 3b | DLS 10 | 0.01071 ± 7.7e-05 | 0.9604 ± 0.00052 | 0.9816 ± 0.00024 | 0.9905 ± 4.9e-05 | 14.85 ± 0.044 |
| Part 3b | LM 30 | 0.01021 ± 5.3e-05 | 0.9884 ± 0.00016 | 0.9954 ± 6e-05 | 0.9913 ± 8.6e-05 | 47.1 ± 0.11 |

### fr3_5d: LM 30 against the Part 3c DLS 10 (λ = 0.1)

- fr3_5d_fmpe_e300_s0: raw vs fr3_5d_fr3_5d_fmpe_e300_s0_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0
- fr3_5d_fmpe_e300_s1_d0: raw vs fr3_5d_fr3_5d_fmpe_e300_s1_d0_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +2.8e-17
- fr3_5d_fmpe_e300_s2_d0: raw vs fr3_5d_fr3_5d_fmpe_e300_s2_d0_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +2.8e-17
- fr3_5d_cfmpe_e300_s0: raw vs fr3_5d_fr3_5d_cfmpe_e300_s0_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0
- fr3_5d_fmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_fmpe_e300_s0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +2.8e-17
- fr3_5d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +2.8e-17
- fr3_5d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +2.8e-17
- fr3_5d_cfmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_cfmpe_e300_s0_ft20e_lr0.0001_fresh_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference (quick check, Err_post not rescored) median position 0 mm; success 1 mm/1° +0

| model | seed | checkpoint | variant | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | refinement s per 10⁶ | total s per 10⁶ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | raw | 0.001661 | 1.605e-04 | 1.893 | 5.447 | 0.2759 | 0.828 | 0.1817 | 0.9608 | 0.03369 | 0.9777 | 0 | 297.5 |
| FMPE α=1 3M | 0 | Task 1 | DLS 10 | 0.001606 | 1.583e-04 | 1.777e-13 | 0.02167 | 2.226e-14 | 0.03244 | 0.9768 | 0.9899 | 0 | 0.9779 | 14.06 | 311.5 |
| FMPE α=1 3M | 0 | Task 1 | LM 30 | 0.001536 | 1.643e-04 | 7.881e-14 | 2.289e-13 | 1.422e-14 | 4.410e-14 | 0.9943 | 0.9977 | 0 | 0.9783 | 44.79 | 342.7 |
| FMPE α=1 3M | 1 | Task 1 | raw | 0.001654 | 1.274e-04 | 1.894 | 5.365 | 0.2755 | 0.8142 | 0.1799 | 0.9616 | 0.0332 | 0.9776 | 0 | 297 |
| FMPE α=1 3M | 1 | Task 1 | DLS 10 | 0.0016 | 1.416e-04 | 1.772e-13 | 0.01981 | 2.226e-14 | 0.03009 | 0.9773 | 0.9902 | 0 | 0.9778 | 14.07 | 311.1 |
| FMPE α=1 3M | 1 | Task 1 | LM 30 | 0.001529 | 1.517e-04 | 7.881e-14 | 2.289e-13 | 1.422e-14 | 4.326e-14 | 0.9945 | 0.9978 | 0 | 0.9782 | 44.48 | 341.9 |
| FMPE α=1 3M | 2 | Task 1 | raw | 0.001717 | 1.326e-04 | 1.922 | 5.54 | 0.279 | 0.8428 | 0.1774 | 0.9597 | 0.03453 | 0.9775 | 0 | 296.8 |
| FMPE α=1 3M | 2 | Task 1 | DLS 10 | 0.001663 | 1.615e-04 | 1.777e-13 | 0.02288 | 2.232e-14 | 0.0334 | 0.9765 | 0.99 | 0 | 0.9778 | 14.04 | 310.8 |
| FMPE α=1 3M | 2 | Task 1 | LM 30 | 0.00159 | 1.575e-04 | 7.972e-14 | 2.289e-13 | 1.422e-14 | 4.410e-14 | 0.9943 | 0.9978 | 0 | 0.9782 | 44.73 | 342.7 |
| cFMPE 3M | 0 | Task 1 | raw | 0.00229 | 3.295e-04 | 2.158 | 7.902 | 0.3099 | 1.28 | 0.1649 | 0.944 | 0.03611 | 0.9744 | 0 | 297.4 |
| cFMPE 3M | 0 | Task 1 | DLS 10 | 0.002211 | 2.670e-04 | 1.777e-13 | 0.03741 | 2.294e-14 | 0.05223 | 0.9741 | 0.988 | 0 | 0.9746 | 14.11 | 311.5 |
| cFMPE 3M | 0 | Task 1 | LM 30 | 0.002116 | 2.638e-04 | 7.980e-14 | 2.289e-13 | 1.422e-14 | 4.805e-14 | 0.9928 | 0.9968 | 0 | 0.9751 | 44.4 | 342.1 |
| FMPE α=1 3M | 0 | Part 3b | raw | 0.001572 | 1.616e-04 | 1.863 | 5.393 | 0.2739 | 0.8289 | 0.186 | 0.9578 | 0.03676 | 0.9786 | 0 | 297.1 |
| FMPE α=1 3M | 0 | Part 3b | DLS 10 | 0.001515 | 1.904e-04 | 1.777e-13 | 0.02876 | 2.232e-14 | 0.04065 | 0.9747 | 0.9888 | 0 | 0.9788 | 14.18 | 311.3 |
| FMPE α=1 3M | 0 | Part 3b | LM 30 | 0.001442 | 2.010e-04 | 7.972e-14 | 2.289e-13 | 1.422e-14 | 4.490e-14 | 0.9937 | 0.9973 | 0 | 0.9792 | 44.59 | 341.4 |
| FMPE α=1 3M | 1 | Part 3b | raw | 0.001557 | 1.509e-04 | 1.856 | 5.309 | 0.2716 | 0.8173 | 0.1872 | 0.9585 | 0.03633 | 0.9786 | 0 | 297 |
| FMPE α=1 3M | 1 | Part 3b | DLS 10 | 0.001504 | 1.733e-04 | 1.777e-13 | 0.02674 | 2.226e-14 | 0.0387 | 0.9751 | 0.989 | 0 | 0.9789 | 14.17 | 311.1 |
| FMPE α=1 3M | 1 | Part 3b | LM 30 | 0.001432 | 1.808e-04 | 7.972e-14 | 2.289e-13 | 1.422e-14 | 4.453e-14 | 0.9938 | 0.9974 | 0 | 0.9793 | 44.66 | 342.4 |
| FMPE α=1 3M | 2 | Part 3b | raw | 0.001599 | 1.572e-04 | 1.882 | 5.468 | 0.2738 | 0.8488 | 0.1845 | 0.9565 | 0.03776 | 0.9785 | 0 | 297.2 |
| FMPE α=1 3M | 2 | Part 3b | DLS 10 | 0.001545 | 2.016e-04 | 1.777e-13 | 0.03077 | 2.232e-14 | 0.04284 | 0.9744 | 0.9887 | 0 | 0.9787 | 14.23 | 311.4 |
| FMPE α=1 3M | 2 | Part 3b | LM 30 | 0.00147 | 2.041e-04 | 7.972e-14 | 2.289e-13 | 1.422e-14 | 4.509e-14 | 0.9937 | 0.9973 | 0 | 0.9792 | 44.5 | 342.1 |
| cFMPE 3M | 0 | Part 3b | raw | 0.002098 | 3.742e-04 | 2.126 | 7.966 | 0.3074 | 1.314 | 0.1691 | 0.9385 | 0.04175 | 0.9761 | 0 | 297.1 |
| cFMPE 3M | 0 | Part 3b | DLS 10 | 0.002018 | 3.114e-04 | 1.777e-13 | 0.0603 | 2.294e-14 | 0.074 | 0.9706 | 0.9861 | 0 | 0.9764 | 14.06 | 311.1 |
| cFMPE 3M | 0 | Part 3b | LM 30 | 0.001916 | 3.361e-04 | 8.122e-14 | 2.306e-13 | 1.422e-14 | 5.009e-14 | 0.9914 | 0.9961 | 0 | 0.9769 | 44.63 | 342.8 |

LM 30 − DLS 10, paired per pose:

| model | seed | checkpoint | Δ Err_post | Δ Err_resim | Δ median pos. (mm) | Δ median rot./axis (°) | Δ success 1 mm/1° | Δ success 10 mm/5° | Δ joint-limit viol. | Δ coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | -6.99e-05 ± 1.5e-05 (better) | +5.99e-06 ± 1.2e-05 (no difference) | -0.000513 ± 0.00013 (better) | -0.000845 ± 0.0002 (better) | +0.0176 ± 0.00095 (better) | +0.00776 ± 0.00052 (better) | +0 ± 0 (no difference) | +0.0004 ± 4.6e-05 (better) |
| FMPE α=1 3M | 1 | Task 1 | -7.04e-05 ± 1.6e-05 (better) | +1.01e-05 ± 1.3e-05 (no difference) | -0.000439 ± 0.00011 (better) | -0.00078 ± 0.00018 (better) | +0.0172 ± 0.0009 (better) | +0.00757 ± 0.00047 (better) | +0 ± 0 (no difference) | +0.000359 ± 4.4e-05 (better) |
| FMPE α=1 3M | 2 | Task 1 | -7.34e-05 ± 1.6e-05 (better) | -4.02e-06 ± 1.5e-05 (no difference) | -0.00055 ± 0.00015 (better) | -0.000932 ± 0.00024 (better) | +0.0179 ± 0.00093 (better) | +0.00775 ± 0.00048 (better) | +0 ± 0 (no difference) | +0.000439 ± 5.9e-05 (better) |
| cFMPE 3M | 0 | Task 1 | -9.52e-05 ± 2.1e-05 (better) | -3.22e-06 ± 2.2e-05 (no difference) | -0.000749 ± 0.00017 (better) | -0.00126 ± 0.00028 (better) | +0.0187 ± 0.001 (better) | +0.0088 ± 0.00055 (better) | +0 ± 0 (no difference) | +0.000493 ± 5.4e-05 (better) |
| FMPE α=1 3M | 0 | Part 3b | -7.31e-05 ± 1.6e-05 (better) | +1.05e-05 ± 1.5e-05 (no difference) | -0.000548 ± 0.00014 (better) | -0.000922 ± 0.00024 (better) | +0.0189 ± 0.00099 (better) | +0.00847 ± 0.00054 (better) | +0 ± 0 (no difference) | +0.000374 ± 4.6e-05 (better) |
| FMPE α=1 3M | 1 | Part 3b | -7.18e-05 ± 1.6e-05 (better) | +7.49e-06 ± 1.4e-05 (no difference) | -0.00047 ± 0.00012 (better) | -0.000832 ± 0.00022 (better) | +0.0187 ± 0.00096 (better) | +0.00841 ± 0.00051 (better) | +0 ± 0 (no difference) | +0.000381 ± 4.3e-05 (better) |
| FMPE α=1 3M | 2 | Part 3b | -7.5e-05 ± 1.5e-05 (better) | +2.49e-06 ± 1.8e-05 (no difference) | -0.000535 ± 0.00013 (better) | -0.000905 ± 0.00021 (better) | +0.0193 ± 0.00097 (better) | +0.00858 ± 0.00051 (better) | +0 ± 0 (no difference) | +0.000427 ± 5.9e-05 (better) |
| cFMPE 3M | 0 | Part 3b | -0.000101 ± 2.2e-05 (better) | +2.47e-05 ± 2.5e-05 (no difference) | -0.000811 ± 0.00019 (better) | -0.00136 ± 0.00031 (better) | +0.0208 ± 0.0011 (better) | +0.00999 ± 0.00062 (better) | +0 ± 0 (no difference) | +0.00044 ± 4.4e-05 (better) |

Part 3b fine-tune − its Task 1 checkpoint, each with the same refinement (paired per pose):

| model | seed | DLS 10: Δ success 1 mm/1° | DLS 10: Δ success 10 mm/5° | DLS 10: Δ Err_post | LM 30: Δ success 1 mm/1° | LM 30: Δ success 10 mm/5° | LM 30: Δ Err_post |
|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | -0.00202 ± 0.00019 (worse) | -0.00113 ± 0.00013 (worse) | -9.06e-05 ± 1.7e-05 (better) | -0.000664 ± 9.9e-05 (worse) | -0.000421 ± 6.7e-05 (worse) | -9.37e-05 ± 1.7e-05 (better) |
| FMPE α=1 3M | 1 | -0.00216 ± 0.00019 (worse) | -0.00123 ± 0.00012 (worse) | -9.55e-05 ± 1.7e-05 (better) | -0.000697 ± 9.9e-05 (worse) | -0.000393 ± 6e-05 (worse) | -9.69e-05 ± 1.7e-05 (better) |
| FMPE α=1 3M | 2 | -0.00207 ± 0.00017 (worse) | -0.00127 ± 0.00011 (worse) | -0.000118 ± 2e-05 (better) | -0.000639 ± 0.0001 (worse) | -0.000435 ± 6.5e-05 (worse) | -0.00012 ± 2e-05 (better) |
| cFMPE 3M | 0 | -0.00346 ± 0.00027 (worse) | -0.00186 ± 0.00017 (worse) | -0.000194 ± 3e-05 (better) | -0.00133 ± 0.00015 (worse) | -0.000678 ± 0.00011 (worse) | -0.0002 ± 3.1e-05 (better) |

FMPE α=1 3M, fr3_5d: mean ± standard deviation over the 3 seeds

| checkpoint | variant | Err_post | success 1 mm/1° | success 10 mm/5° | coverage | refinement s per 10⁶ |
|---|---|---|---|---|---|---|
| Task 1 | raw | 0.001677 ± 3.5e-05 | 0.1797 ± 0.0021 | 0.9607 ± 0.00097 | 0.9776 ± 7.2e-05 | 0 ± 0 |
| Task 1 | DLS 10 | 0.001623 ± 3.5e-05 | 0.9768 ± 0.00042 | 0.9901 ± 0.00014 | 0.9778 ± 7.9e-05 | 14.06 ± 0.015 |
| Task 1 | LM 30 | 0.001552 ± 3.3e-05 | 0.9944 ± 0.00011 | 0.9977 ± 3.8e-05 | 0.9782 ± 8e-05 | 44.67 ± 0.17 |
| Part 3b | raw | 0.001576 ± 2.1e-05 | 0.1859 ± 0.0014 | 0.9576 ± 0.001 | 0.9786 ± 7.4e-05 | 0 ± 0 |
| Part 3b | DLS 10 | 0.001521 ± 2.1e-05 | 0.9748 ± 0.00037 | 0.9888 ± 0.00012 | 0.9788 ± 7.6e-05 | 14.19 ± 0.035 |
| Part 3b | LM 30 | 0.001448 ± 1.9e-05 | 0.9937 ± 8.4e-05 | 0.9973 ± 5e-05 | 0.9792 ± 5.5e-05 | 44.58 ± 0.083 |
