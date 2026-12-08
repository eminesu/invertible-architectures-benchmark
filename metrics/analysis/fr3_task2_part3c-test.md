## Part 3c, test: refinement of the samples, euler:64, evaluation seed 0

Each model's variants score the same samples; its raw samples are those of its Part 1 (Task 1 checkpoints) or Part 3b (fine-tunes) test result. Differences are per pose, mean ± standard error (better/worse: beyond 2 standard errors). Times are per 10⁶ samples.

### fr3_6d: DLS 10 step(s), λ = 0.1, and clamp

- fr3_6d_fmpe_e300_s0: raw vs fr3_6d_fr3_6d_fmpe_e300_s0_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_6d_fmpe_e300_s1_d0: raw vs fr3_6d_fr3_6d_fmpe_e300_s1_d0_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_6d_fmpe_e300_s2_d0: raw vs fr3_6d_fr3_6d_fmpe_e300_s2_d0_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_6d_cfmpe_e300_s0: raw vs fr3_6d_fr3_6d_cfmpe_e300_s0_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_6d_fmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_fmpe_e300_s0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_6d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_6d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_6d_cfmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_6d_fr3_6d_cfmpe_e300_s0_ft20e_lr0.0001_fresh_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0

| model | seed | checkpoint | variant | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | refinement s per 10⁶ | total s per 10⁶ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | raw | 0.01319 | 0.001164 | 2.443 | 6.822 | 0.5689 | 1.715 | 0.09892 | 0.9406 | 0.04845 | 0.9859 | 0 | 299 |
| FMPE α=1 3M | 0 | Task 1 | clamp | 0.0132 | 0.00187 | 2.466 | 7.627 | 0.5741 | 2.056 | 0.09926 | 0.9654 | 0 | 0.986 | 0.09279 | 299.1 |
| FMPE α=1 3M | 0 | Task 1 | DLS | 0.01166 | 7.852e-04 | 2.247e-13 | 0.09851 | 3.988e-14 | 0.1928 | 0.9637 | 0.9836 | 0 | 0.9893 | 14.99 | 314 |
| FMPE α=1 3M | 1 | Task 1 | raw | 0.01303 | 0.001155 | 2.425 | 6.795 | 0.5629 | 1.7 | 0.09962 | 0.9404 | 0.04855 | 0.9858 | 0 | 299.6 |
| FMPE α=1 3M | 1 | Task 1 | clamp | 0.01304 | 0.001859 | 2.447 | 7.577 | 0.568 | 2.036 | 0.09998 | 0.966 | 0 | 0.9859 | 0.09 | 299.7 |
| FMPE α=1 3M | 1 | Task 1 | DLS | 0.0116 | 7.395e-04 | 2.242e-13 | 0.09044 | 3.995e-14 | 0.1814 | 0.9645 | 0.9842 | 0 | 0.9892 | 15.1 | 314.7 |
| FMPE α=1 3M | 2 | Task 1 | raw | 0.01291 | 0.00116 | 2.438 | 6.768 | 0.5683 | 1.737 | 0.09924 | 0.9406 | 0.04836 | 0.986 | 0 | 298.3 |
| FMPE α=1 3M | 2 | Task 1 | clamp | 0.01292 | 0.001875 | 2.46 | 7.561 | 0.5736 | 2.102 | 0.09962 | 0.9654 | 0 | 0.9861 | 0.08844 | 298.4 |
| FMPE α=1 3M | 2 | Task 1 | DLS | 0.0114 | 7.511e-04 | 2.243e-13 | 0.09918 | 4.043e-14 | 0.1937 | 0.9638 | 0.9838 | 0 | 0.9894 | 14.98 | 313.3 |
| cFMPE 3M | 0 | Task 1 | raw | 0.01824 | 0.002374 | 3.035 | 11.31 | 0.6888 | 2.761 | 0.07894 | 0.8945 | 0.05311 | 0.9751 | 0 | 313.3 |
| cFMPE 3M | 0 | Task 1 | clamp | 0.01825 | 0.003264 | 3.059 | 12.68 | 0.6944 | 3.209 | 0.07907 | 0.9158 | 0 | 0.9753 | 0.08537 | 313.4 |
| cFMPE 3M | 0 | Task 1 | DLS | 0.01594 | 0.001341 | 2.289e-13 | 0.1946 | 5.283e-14 | 0.3113 | 0.9575 | 0.9793 | 0 | 0.9847 | 14.98 | 328.3 |
| FMPE α=1 3M | 0 | Part 3b | raw | 0.01229 | 0.001402 | 2.414 | 6.78 | 0.5636 | 1.767 | 0.1013 | 0.9359 | 0.05315 | 0.9873 | 0 | 297.8 |
| FMPE α=1 3M | 0 | Part 3b | clamp | 0.0123 | 0.002253 | 2.439 | 7.76 | 0.5694 | 2.187 | 0.1017 | 0.9625 | 0 | 0.9873 | 0.08699 | 297.9 |
| FMPE α=1 3M | 0 | Part 3b | DLS | 0.01079 | 9.513e-04 | 2.276e-13 | 0.134 | 4.135e-14 | 0.241 | 0.9604 | 0.9815 | 0 | 0.9905 | 14.89 | 312.7 |
| FMPE α=1 3M | 1 | Part 3b | raw | 0.01207 | 0.001394 | 2.386 | 6.767 | 0.5599 | 1.739 | 0.1034 | 0.9357 | 0.05353 | 0.9871 | 0 | 297.8 |
| FMPE α=1 3M | 1 | Part 3b | clamp | 0.01209 | 0.00224 | 2.41 | 7.712 | 0.5657 | 2.16 | 0.1038 | 0.9631 | 0 | 0.9872 | 0.08569 | 297.9 |
| FMPE α=1 3M | 1 | Part 3b | DLS | 0.01065 | 9.142e-04 | 2.276e-13 | 0.1248 | 4.177e-14 | 0.2308 | 0.9609 | 0.9819 | 0 | 0.9904 | 14.84 | 312.6 |
| FMPE α=1 3M | 2 | Part 3b | raw | 0.01215 | 0.001464 | 2.4 | 6.768 | 0.5639 | 1.779 | 0.1035 | 0.9352 | 0.05368 | 0.9873 | 0 | 297.6 |
| FMPE α=1 3M | 2 | Part 3b | clamp | 0.01216 | 0.002335 | 2.425 | 7.754 | 0.5699 | 2.234 | 0.1039 | 0.9621 | 0 | 0.9874 | 0.08734 | 297.7 |
| FMPE α=1 3M | 2 | Part 3b | DLS | 0.01067 | 9.864e-04 | 2.289e-13 | 0.141 | 4.237e-14 | 0.2492 | 0.9599 | 0.9815 | 0 | 0.9905 | 14.8 | 312.4 |
| cFMPE 3M | 0 | Part 3b | raw | 0.01679 | 0.002876 | 2.985 | 11.56 | 0.6873 | 2.869 | 0.08216 | 0.8862 | 0.06244 | 0.9785 | 0 | 313.9 |
| cFMPE 3M | 0 | Part 3b | clamp | 0.0168 | 0.004063 | 3.011 | 13.41 | 0.6941 | 3.492 | 0.0823 | 0.9099 | 0 | 0.9787 | 0.08574 | 314 |
| cFMPE 3M | 0 | Part 3b | DLS | 0.01454 | 0.001773 | 2.293e-13 | 0.3587 | 5.943e-14 | 0.467 | 0.9506 | 0.975 | 0 | 0.9877 | 15.03 | 328.9 |

Variant − raw, paired per pose:

| model | seed | checkpoint | variant | Δ Err_post | Δ Err_resim | Δ median pos. (mm) | Δ median rot./axis (°) | Δ success 1 mm/1° | Δ success 10 mm/5° | Δ joint-limit viol. | Δ coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | clamp | +1.14e-05 ± 1.9e-06 (worse) | +0.000706 ± 4e-05 (worse) | +0.0295 ± 0.0024 (worse) | +0.00885 ± 0.00075 (worse) | +0.000337 ± 2.7e-05 (better) | +0.0248 ± 0.00093 (better) | -0.0484 ± 0.0016 (better) | +8e-05 ± 1.3e-05 (better) |
| FMPE α=1 3M | 0 | Task 1 | DLS | -0.00153 ± 0.00011 (better) | -0.000379 ± 0.00022 (no difference) | -2.56 ± 0.024 (better) | -0.623 ± 0.01 (better) | +0.865 ± 0.0021 (better) | +0.043 ± 0.0015 (better) | -0.0484 ± 0.0016 (better) | +0.00339 ± 0.00041 (better) |
| FMPE α=1 3M | 1 | Task 1 | clamp | +1.25e-05 ± 2e-06 (worse) | +0.000703 ± 3.7e-05 (worse) | +0.0271 ± 0.002 (worse) | +0.00768 ± 0.00059 (worse) | +0.000355 ± 2.9e-05 (better) | +0.0256 ± 0.00095 (better) | -0.0486 ± 0.0015 (better) | +0.0001 ± 1.4e-05 (better) |
| FMPE α=1 3M | 1 | Task 1 | DLS | -0.00143 ± 9.2e-05 (better) | -0.000416 ± 0.00024 (no difference) | -2.56 ± 0.024 (better) | -0.619 ± 0.01 (better) | +0.865 ± 0.0021 (better) | +0.0437 ± 0.0015 (better) | -0.0486 ± 0.0015 (better) | +0.00342 ± 0.00042 (better) |
| FMPE α=1 3M | 2 | Task 1 | clamp | +1.11e-05 ± 1.5e-06 (worse) | +0.000715 ± 3.7e-05 (worse) | +0.0268 ± 0.0019 (worse) | +0.00839 ± 0.00073 (worse) | +0.000383 ± 2.9e-05 (better) | +0.0248 ± 0.00089 (better) | -0.0484 ± 0.0015 (better) | +9.6e-05 ± 1.4e-05 (better) |
| FMPE α=1 3M | 2 | Task 1 | DLS | -0.00151 ± 0.00011 (better) | -0.000409 ± 0.00023 (no difference) | -2.56 ± 0.024 (better) | -0.625 ± 0.01 (better) | +0.865 ± 0.0021 (better) | +0.0433 ± 0.0015 (better) | -0.0484 ± 0.0015 (better) | +0.00347 ± 0.00043 (better) |
| cFMPE 3M | 0 | Task 1 | clamp | +1.3e-05 ± 1.6e-06 (worse) | +0.00089 ± 4.2e-05 (worse) | +0.0343 ± 0.0028 (worse) | +0.01 ± 0.00089 (worse) | +0.00013 ± 1.6e-05 (better) | +0.0214 ± 0.00079 (better) | -0.0531 ± 0.0017 (better) | +0.000194 ± 2.2e-05 (better) |
| cFMPE 3M | 0 | Task 1 | DLS | -0.0023 ± 0.00016 (better) | -0.00103 ± 0.00038 (better) | -3.29 ± 0.043 (better) | -0.777 ± 0.014 (better) | +0.879 ± 0.0023 (better) | +0.0849 ± 0.0027 (better) | -0.0531 ± 0.0017 (better) | +0.00963 ± 0.00075 (better) |
| FMPE α=1 3M | 0 | Part 3b | clamp | +1.09e-05 ± 1.9e-06 (worse) | +0.000852 ± 4.6e-05 (worse) | +0.0328 ± 0.0024 (worse) | +0.0104 ± 0.00091 (worse) | +0.000416 ± 2.8e-05 (better) | +0.0266 ± 0.00095 (better) | -0.0532 ± 0.0017 (better) | +7.7e-05 ± 1.2e-05 (better) |
| FMPE α=1 3M | 0 | Part 3b | DLS | -0.00149 ± 0.0001 (better) | -0.000451 ± 0.00026 (no difference) | -2.53 ± 0.024 (better) | -0.619 ± 0.01 (better) | +0.859 ± 0.0021 (better) | +0.0456 ± 0.0015 (better) | -0.0532 ± 0.0017 (better) | +0.00322 ± 0.00041 (better) |
| FMPE α=1 3M | 1 | Part 3b | clamp | +1.23e-05 ± 2e-06 (worse) | +0.000846 ± 4.6e-05 (worse) | +0.03 ± 0.002 (worse) | +0.00887 ± 0.00067 (worse) | +0.000395 ± 3e-05 (better) | +0.0274 ± 0.00098 (better) | -0.0535 ± 0.0016 (better) | +9.4e-05 ± 1.6e-05 (better) |
| FMPE α=1 3M | 1 | Part 3b | DLS | -0.00142 ± 9.3e-05 (better) | -0.00048 ± 0.00031 (no difference) | -2.51 ± 0.024 (better) | -0.617 ± 0.011 (better) | +0.858 ± 0.0022 (better) | +0.0462 ± 0.0016 (better) | -0.0535 ± 0.0016 (better) | +0.00336 ± 0.00042 (better) |
| FMPE α=1 3M | 2 | Part 3b | clamp | +1.26e-05 ± 1.9e-06 (worse) | +0.000871 ± 4.7e-05 (worse) | +0.031 ± 0.0021 (worse) | +0.00983 ± 0.00091 (worse) | +0.000407 ± 2.9e-05 (better) | +0.0269 ± 0.00092 (better) | -0.0537 ± 0.0016 (better) | +7.8e-05 ± 1.1e-05 (better) |
| FMPE α=1 3M | 2 | Part 3b | DLS | -0.00148 ± 0.00011 (better) | -0.000478 ± 0.00028 (no difference) | -2.53 ± 0.024 (better) | -0.624 ± 0.011 (better) | +0.856 ± 0.0022 (better) | +0.0462 ± 0.0016 (better) | -0.0537 ± 0.0016 (better) | +0.00321 ± 0.00039 (better) |
| cFMPE 3M | 0 | Part 3b | clamp | +1.19e-05 ± 1.6e-06 (worse) | +0.00119 ± 5.4e-05 (worse) | +0.0428 ± 0.0039 (worse) | +0.0134 ± 0.0012 (worse) | +0.000142 ± 1.4e-05 (better) | +0.0237 ± 0.00083 (better) | -0.0624 ± 0.0019 (better) | +0.000232 ± 3e-05 (better) |
| cFMPE 3M | 0 | Part 3b | DLS | -0.00225 ± 0.00017 (better) | -0.0011 ± 0.00052 (better) | -3.25 ± 0.044 (better) | -0.78 ± 0.016 (better) | +0.868 ± 0.0024 (better) | +0.0888 ± 0.0027 (better) | -0.0624 ± 0.0019 (better) | +0.00921 ± 0.0007 (better) |

Part 3b fine-tune − its Task 1 checkpoint, each with the same variant (paired per pose):

| model | seed | raw: Δ success 10 mm/5° | raw: Δ Err_post | clamp: Δ success 10 mm/5° | clamp: Δ Err_post | DLS: Δ success 10 mm/5° | DLS: Δ Err_post |
|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | -0.0047 ± 0.00031 (worse) | -0.000906 ± 0.00011 (better) | -0.00292 ± 0.00027 (worse) | -0.000907 ± 0.00011 (better) | -0.00207 ± 0.00018 (worse) | -0.000869 ± 0.00011 (better) |
| FMPE α=1 3M | 1 | -0.0047 ± 0.00031 (worse) | -0.000953 ± 0.00011 (better) | -0.00292 ± 0.00027 (worse) | -0.000954 ± 0.00011 (better) | -0.00226 ± 0.00016 (worse) | -0.000949 ± 0.00012 (better) |
| FMPE α=1 3M | 2 | -0.00537 ± 0.00033 (worse) | -0.000761 ± 0.00011 (better) | -0.00332 ± 0.00028 (worse) | -0.00076 ± 0.00011 (better) | -0.00237 ± 0.00017 (worse) | -0.000731 ± 0.00012 (better) |
| cFMPE 3M | 0 | -0.00832 ± 0.00066 (worse) | -0.00145 ± 0.00019 (better) | -0.00596 ± 0.00061 (worse) | -0.00145 ± 0.00019 (better) | -0.00436 ± 0.00029 (worse) | -0.0014 ± 0.0002 (better) |

FMPE α=1 3M, fr3_6d: mean ± standard deviation over the 3 seeds

| checkpoint | variant | Err_post | pos. median (mm) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage |
|---|---|---|---|---|---|---|---|
| Task 1 | raw | 0.01304 ± 0.00014 | 2.435 ± 0.0093 | 0.09926 ± 0.00035 | 0.9405 ± 8.6e-05 | 0.04845 ± 9.8e-05 | 0.9859 ± 0.0001 |
| Task 1 | clamp | 0.01306 ± 0.00014 | 2.457 ± 0.0096 | 0.09962 ± 0.00036 | 0.9656 ± 0.00035 | 0 ± 0 | 0.986 ± 9.9e-05 |
| Task 1 | DLS | 0.01155 ± 0.00014 | 2.244e-13 ± 2.8e-16 | 0.964 ± 0.00045 | 0.9839 ± 0.00028 | 0 ± 0 | 0.9893 ± 0.00012 |
| Part 3b | raw | 0.01217 ± 0.00011 | 2.4 ± 0.014 | 0.1027 ± 0.0012 | 0.9356 ± 0.00036 | 0.05346 ± 0.00027 | 0.9872 ± 0.00013 |
| Part 3b | clamp | 0.01218 ± 0.00011 | 2.425 ± 0.014 | 0.1031 ± 0.0012 | 0.9626 ± 0.00051 | 0 ± 0 | 0.9873 ± 0.00012 |
| Part 3b | DLS | 0.01071 ± 7.7e-05 | 2.28e-13 ± 7.3e-16 | 0.9604 ± 0.00052 | 0.9816 ± 0.00024 | 0 ± 0 | 0.9905 ± 4.9e-05 |

### fr3_5d: DLS 10 step(s), λ = 0.1, and clamp

- fr3_5d_fmpe_e300_s0: raw vs fr3_5d_fr3_5d_fmpe_e300_s0_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_5d_fmpe_e300_s1_d0: raw vs fr3_5d_fr3_5d_fmpe_e300_s1_d0_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_5d_fmpe_e300_s2_d0: raw vs fr3_5d_fr3_5d_fmpe_e300_s2_d0_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_5d_cfmpe_e300_s0: raw vs fr3_5d_fr3_5d_cfmpe_e300_s0_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_5d_fmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_fmpe_e300_s0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_5d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_fmpe_e300_s1_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_5d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_fmpe_e300_s2_d0_ft20e_lr0.0001_fresh_t2_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0
- fr3_5d_cfmpe_e300_s0_ft20e_lr0.0001_fresh: raw vs fr3_5d_fr3_5d_cfmpe_e300_s0_ft20e_lr0.0001_fresh_t2_width1-1-1-1-1-1-1_eulerx64: largest per-pose difference Err_post 0, median position 0 mm; success 1 mm/1° +0

| model | seed | checkpoint | variant | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | refinement s per 10⁶ | total s per 10⁶ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | raw | 0.001661 | 1.605e-04 | 1.893 | 5.447 | 0.2759 | 0.828 | 0.1817 | 0.9608 | 0.03369 | 0.9777 | 0 | 297.5 |
| FMPE α=1 3M | 0 | Task 1 | clamp | 0.001662 | 2.822e-04 | 1.905 | 5.926 | 0.2775 | 0.9027 | 0.1826 | 0.9803 | 0 | 0.9777 | 0.1192 | 297.6 |
| FMPE α=1 3M | 0 | Task 1 | DLS | 0.001606 | 1.583e-04 | 1.777e-13 | 0.02167 | 2.226e-14 | 0.03244 | 0.9768 | 0.9899 | 0 | 0.9779 | 14.06 | 311.5 |
| FMPE α=1 3M | 1 | Task 1 | raw | 0.001654 | 1.274e-04 | 1.894 | 5.365 | 0.2755 | 0.8142 | 0.1799 | 0.9616 | 0.0332 | 0.9776 | 0 | 297 |
| FMPE α=1 3M | 1 | Task 1 | clamp | 0.001654 | 2.480e-04 | 1.906 | 5.839 | 0.2772 | 0.8895 | 0.1808 | 0.9808 | 0 | 0.9776 | 0.09822 | 297.1 |
| FMPE α=1 3M | 1 | Task 1 | DLS | 0.0016 | 1.416e-04 | 1.772e-13 | 0.01981 | 2.226e-14 | 0.03009 | 0.9773 | 0.9902 | 0 | 0.9778 | 14.07 | 311.1 |
| FMPE α=1 3M | 2 | Task 1 | raw | 0.001717 | 1.326e-04 | 1.922 | 5.54 | 0.279 | 0.8428 | 0.1774 | 0.9597 | 0.03453 | 0.9775 | 0 | 296.8 |
| FMPE α=1 3M | 2 | Task 1 | clamp | 0.001717 | 2.601e-04 | 1.935 | 6.043 | 0.2807 | 0.93 | 0.1782 | 0.9795 | 0 | 0.9775 | 0.08631 | 296.9 |
| FMPE α=1 3M | 2 | Task 1 | DLS | 0.001663 | 1.615e-04 | 1.777e-13 | 0.02288 | 2.232e-14 | 0.0334 | 0.9765 | 0.99 | 0 | 0.9778 | 14.04 | 310.8 |
| cFMPE 3M | 0 | Task 1 | raw | 0.00229 | 3.295e-04 | 2.158 | 7.902 | 0.3099 | 1.28 | 0.1649 | 0.944 | 0.03611 | 0.9744 | 0 | 297.4 |
| cFMPE 3M | 0 | Task 1 | clamp | 0.002291 | 4.946e-04 | 2.17 | 8.628 | 0.3113 | 1.394 | 0.1654 | 0.9622 | 0 | 0.9744 | 0.08643 | 297.4 |
| cFMPE 3M | 0 | Task 1 | DLS | 0.002211 | 2.670e-04 | 1.777e-13 | 0.03741 | 2.294e-14 | 0.05223 | 0.9741 | 0.988 | 0 | 0.9746 | 14.11 | 311.5 |
| FMPE α=1 3M | 0 | Part 3b | raw | 0.001572 | 1.616e-04 | 1.863 | 5.393 | 0.2739 | 0.8289 | 0.186 | 0.9578 | 0.03676 | 0.9786 | 0 | 297.1 |
| FMPE α=1 3M | 0 | Part 3b | clamp | 0.001572 | 3.112e-04 | 1.877 | 5.938 | 0.2757 | 0.9189 | 0.187 | 0.9787 | 0 | 0.9786 | 0.09496 | 297.2 |
| FMPE α=1 3M | 0 | Part 3b | DLS | 0.001515 | 1.904e-04 | 1.777e-13 | 0.02876 | 2.232e-14 | 0.04065 | 0.9747 | 0.9888 | 0 | 0.9788 | 14.18 | 311.3 |
| FMPE α=1 3M | 1 | Part 3b | raw | 0.001557 | 1.509e-04 | 1.856 | 5.309 | 0.2716 | 0.8173 | 0.1872 | 0.9585 | 0.03633 | 0.9786 | 0 | 297 |
| FMPE α=1 3M | 1 | Part 3b | clamp | 0.001558 | 2.961e-04 | 1.869 | 5.859 | 0.2734 | 0.9086 | 0.1881 | 0.9792 | 0 | 0.9787 | 0.09022 | 297.1 |
| FMPE α=1 3M | 1 | Part 3b | DLS | 0.001504 | 1.733e-04 | 1.777e-13 | 0.02674 | 2.226e-14 | 0.0387 | 0.9751 | 0.989 | 0 | 0.9789 | 14.17 | 311.1 |
| FMPE α=1 3M | 2 | Part 3b | raw | 0.001599 | 1.572e-04 | 1.882 | 5.468 | 0.2738 | 0.8488 | 0.1845 | 0.9565 | 0.03776 | 0.9785 | 0 | 297.2 |
| FMPE α=1 3M | 2 | Part 3b | clamp | 0.001599 | 3.125e-04 | 1.896 | 6.051 | 0.2758 | 0.9502 | 0.1854 | 0.9778 | 0 | 0.9785 | 0.08764 | 297.3 |
| FMPE α=1 3M | 2 | Part 3b | DLS | 0.001545 | 2.016e-04 | 1.777e-13 | 0.03077 | 2.232e-14 | 0.04284 | 0.9744 | 0.9887 | 0 | 0.9787 | 14.23 | 311.4 |
| cFMPE 3M | 0 | Part 3b | raw | 0.002098 | 3.742e-04 | 2.126 | 7.966 | 0.3074 | 1.314 | 0.1691 | 0.9385 | 0.04175 | 0.9761 | 0 | 297.1 |
| cFMPE 3M | 0 | Part 3b | clamp | 0.002099 | 5.822e-04 | 2.138 | 8.882 | 0.309 | 1.46 | 0.1698 | 0.9593 | 0 | 0.9762 | 0.09433 | 297.2 |
| cFMPE 3M | 0 | Part 3b | DLS | 0.002018 | 3.114e-04 | 1.777e-13 | 0.0603 | 2.294e-14 | 0.074 | 0.9706 | 0.9861 | 0 | 0.9764 | 14.06 | 311.1 |

Variant − raw, paired per pose:

| model | seed | checkpoint | variant | Δ Err_post | Δ Err_resim | Δ median pos. (mm) | Δ median rot./axis (°) | Δ success 1 mm/1° | Δ success 10 mm/5° | Δ joint-limit viol. | Δ coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | Task 1 | clamp | +2.95e-07 ± 1.4e-07 (worse) | +0.000122 ± 7.5e-06 (worse) | +0.0151 ± 0.0012 (worse) | +0.00205 ± 0.00021 (worse) | +0.000908 ± 4.1e-05 (better) | +0.0196 ± 0.00072 (better) | -0.0337 ± 0.0011 (better) | +2.8e-05 ± 5.2e-06 (better) |
| FMPE α=1 3M | 0 | Task 1 | DLS | -5.57e-05 ± 1e-05 (better) | -2.23e-06 ± 1.5e-05 (no difference) | -1.99 ± 0.019 (better) | -0.291 ± 0.003 (better) | +0.795 ± 0.0027 (better) | +0.0292 ± 0.001 (better) | -0.0337 ± 0.0011 (better) | +0.000259 ± 4.2e-05 (better) |
| FMPE α=1 3M | 1 | Task 1 | clamp | +3.04e-07 ± 9e-08 (worse) | +0.000121 ± 6.8e-06 (worse) | +0.0134 ± 0.00097 (worse) | +0.00251 ± 0.00024 (worse) | +0.000807 ± 3.9e-05 (better) | +0.0192 ± 0.00074 (better) | -0.0332 ± 0.0011 (better) | +2.2e-05 ± 5.4e-06 (better) |
| FMPE α=1 3M | 1 | Task 1 | DLS | -5.38e-05 ± 8.6e-06 (better) | +1.43e-05 ± 1.2e-05 (no difference) | -1.99 ± 0.018 (better) | -0.29 ± 0.003 (better) | +0.797 ± 0.0027 (better) | +0.0286 ± 0.001 (better) | -0.0332 ± 0.0011 (better) | +0.000238 ± 5e-05 (better) |
| FMPE α=1 3M | 2 | Task 1 | clamp | +3.89e-07 ± 1.4e-07 (worse) | +0.000128 ± 7.3e-06 (worse) | +0.0155 ± 0.0011 (worse) | +0.00256 ± 0.00022 (worse) | +0.000816 ± 3.6e-05 (better) | +0.0198 ± 0.00074 (better) | -0.0345 ± 0.0012 (better) | +3.6e-05 ± 6.2e-06 (better) |
| FMPE α=1 3M | 2 | Task 1 | DLS | -5.35e-05 ± 8.7e-06 (better) | +2.9e-05 ± 1.4e-05 (worse) | -2.03 ± 0.02 (better) | -0.294 ± 0.003 (better) | +0.799 ± 0.0027 (better) | +0.0303 ± 0.0011 (better) | -0.0345 ± 0.0012 (better) | +0.000251 ± 4e-05 (better) |
| cFMPE 3M | 0 | Task 1 | clamp | +5.79e-07 ± 1.2e-07 (worse) | +0.000165 ± 9.5e-06 (worse) | +0.0189 ± 0.0017 (worse) | +0.00273 ± 0.00025 (worse) | +0.000519 ± 2.9e-05 (better) | +0.0183 ± 0.00069 (better) | -0.0361 ± 0.0012 (better) | +3.2e-05 ± 5.7e-06 (better) |
| cFMPE 3M | 0 | Task 1 | DLS | -7.92e-05 ± 1.1e-05 (better) | -6.25e-05 ± 3e-05 (better) | -2.34 ± 0.03 (better) | -0.345 ± 0.0056 (better) | +0.809 ± 0.003 (better) | +0.044 ± 0.0016 (better) | -0.0361 ± 0.0012 (better) | +0.000268 ± 5.2e-05 (better) |
| FMPE α=1 3M | 0 | Part 3b | clamp | +2.41e-07 ± 1.7e-07 (no difference) | +0.00015 ± 9.4e-06 (worse) | +0.0168 ± 0.0012 (worse) | +0.00249 ± 0.00019 (worse) | +0.000936 ± 4.1e-05 (better) | +0.021 ± 0.00074 (better) | -0.0368 ± 0.0012 (better) | +2.4e-05 ± 5.2e-06 (better) |
| FMPE α=1 3M | 0 | Part 3b | DLS | -5.64e-05 ± 9.3e-06 (better) | +2.88e-05 ± 1.7e-05 (no difference) | -1.96 ± 0.019 (better) | -0.289 ± 0.003 (better) | +0.789 ± 0.0027 (better) | +0.0311 ± 0.0011 (better) | -0.0368 ± 0.0012 (better) | +0.00026 ± 5e-05 (better) |
| FMPE α=1 3M | 1 | Part 3b | clamp | +2.96e-07 ± 1e-07 (worse) | +0.000145 ± 9.3e-06 (worse) | +0.0158 ± 0.0012 (worse) | +0.00292 ± 0.00028 (worse) | +0.000871 ± 3.7e-05 (better) | +0.0207 ± 0.00078 (better) | -0.0363 ± 0.0012 (better) | +2.4e-05 ± 5.4e-06 (better) |
| FMPE α=1 3M | 1 | Part 3b | DLS | -5.31e-05 ± 7.8e-06 (better) | +2.24e-05 ± 1.7e-05 (no difference) | -1.94 ± 0.018 (better) | -0.286 ± 0.0029 (better) | +0.788 ± 0.0027 (better) | +0.0305 ± 0.0011 (better) | -0.0363 ± 0.0012 (better) | +0.000243 ± 4.7e-05 (better) |
| FMPE α=1 3M | 2 | Part 3b | clamp | +2.97e-07 ± 1.3e-07 (worse) | +0.000155 ± 9.5e-06 (worse) | +0.0174 ± 0.0013 (worse) | +0.00282 ± 0.00022 (worse) | +0.000915 ± 3.8e-05 (better) | +0.0213 ± 0.00077 (better) | -0.0378 ± 0.0012 (better) | +2.7e-05 ± 5.3e-06 (better) |
| FMPE α=1 3M | 2 | Part 3b | DLS | -5.41e-05 ± 8.1e-06 (better) | +4.44e-05 ± 1.7e-05 (worse) | -1.98 ± 0.019 (better) | -0.289 ± 0.003 (better) | +0.79 ± 0.0028 (better) | +0.0323 ± 0.0011 (better) | -0.0378 ± 0.0012 (better) | +0.000239 ± 4.7e-05 (better) |
| cFMPE 3M | 0 | Part 3b | clamp | +3.72e-07 ± 1.4e-07 (worse) | +0.000208 ± 1.2e-05 (worse) | +0.0228 ± 0.0024 (worse) | +0.00339 ± 0.00032 (worse) | +0.000622 ± 3e-05 (better) | +0.0209 ± 0.00076 (better) | -0.0418 ± 0.0014 (better) | +4.4e-05 ± 7.2e-06 (better) |
| cFMPE 3M | 0 | Part 3b | DLS | -8.08e-05 ± 1.1e-05 (better) | -6.27e-05 ± 3.7e-05 (no difference) | -2.31 ± 0.03 (better) | -0.344 ± 0.0058 (better) | +0.801 ± 0.003 (better) | +0.0477 ± 0.0016 (better) | -0.0418 ± 0.0014 (better) | +0.000305 ± 5e-05 (better) |

Part 3b fine-tune − its Task 1 checkpoint, each with the same variant (paired per pose):

| model | seed | raw: Δ success 10 mm/5° | raw: Δ Err_post | clamp: Δ success 10 mm/5° | clamp: Δ Err_post | DLS: Δ success 10 mm/5° | DLS: Δ Err_post |
|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | -0.00302 ± 0.00023 (worse) | -8.99e-05 ± 1.7e-05 (better) | -0.00163 ± 0.00018 (worse) | -8.99e-05 ± 1.7e-05 (better) | -0.00113 ± 0.00013 (worse) | -9.06e-05 ± 1.7e-05 (better) |
| FMPE α=1 3M | 1 | -0.00313 ± 0.00022 (worse) | -9.62e-05 ± 1.7e-05 (better) | -0.00164 ± 0.00017 (worse) | -9.62e-05 ± 1.7e-05 (better) | -0.00123 ± 0.00012 (worse) | -9.55e-05 ± 1.7e-05 (better) |
| FMPE α=1 3M | 2 | -0.00323 ± 0.00022 (worse) | -0.000118 ± 2e-05 (better) | -0.00168 ± 0.00016 (worse) | -0.000118 ± 2e-05 (better) | -0.00127 ± 0.00011 (worse) | -0.000118 ± 2e-05 (better) |
| cFMPE 3M | 0 | -0.00552 ± 0.0004 (worse) | -0.000192 ± 3e-05 (better) | -0.00291 ± 0.00034 (worse) | -0.000192 ± 3e-05 (better) | -0.00186 ± 0.00017 (worse) | -0.000194 ± 3e-05 (better) |

FMPE α=1 3M, fr3_5d: mean ± standard deviation over the 3 seeds

| checkpoint | variant | Err_post | pos. median (mm) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage |
|---|---|---|---|---|---|---|---|
| Task 1 | raw | 0.001677 ± 3.5e-05 | 1.903 ± 0.017 | 0.1797 ± 0.0021 | 0.9607 ± 0.00097 | 0.03381 ± 0.00068 | 0.9776 ± 7.2e-05 |
| Task 1 | clamp | 0.001678 ± 3.5e-05 | 1.915 ± 0.017 | 0.1805 ± 0.0022 | 0.9802 ± 0.00067 | 0 ± 0 | 0.9776 ± 7e-05 |
| Task 1 | DLS | 0.001623 ± 3.5e-05 | 1.776e-13 ± 2.9e-16 | 0.9768 ± 0.00042 | 0.9901 ± 0.00014 | 0 ± 0 | 0.9778 ± 7.9e-05 |
| Part 3b | raw | 0.001576 ± 2.1e-05 | 1.867 ± 0.013 | 0.1859 ± 0.0014 | 0.9576 ± 0.001 | 0.03695 ± 0.00073 | 0.9786 ± 7.4e-05 |
| Part 3b | clamp | 0.001576 ± 2.1e-05 | 1.881 ± 0.014 | 0.1868 ± 0.0013 | 0.9785 ± 0.0007 | 0 ± 0 | 0.9786 ± 7.3e-05 |
| Part 3b | DLS | 0.001521 ± 2.1e-05 | 1.777e-13 ± 3.1e-29 | 0.9748 ± 0.00037 | 0.9888 ± 0.00012 | 0 ± 0 | 0.9788 ± 7.6e-05 |
