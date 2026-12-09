## Part 2, validation: latent settings at euler:64, seed-0 checkpoints, evaluation seed 0

### FMPE α=1 3M, fr3_6d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.01316 | 7.416e-04 | 2.332 | 6.605 | 0.542 | 1.713 | 0.1054 | 0.9464 | 0.04338 | 0.9855 | 289.9 | 0 | 0 | calibrated | -0.01079 | calibrated | -0.02605 | 0.991 | 0 | – | reference | – | 0.005054 |
| scale0.75 | 0.03418 | 5.170e-04 | 2.121 | 5.777 | 0.494 | 1.443 | 0.1294 | 0.9751 | 0.01847 | 0.9391 | 289.2 | 0 | 0 | over-confident | -0.0603 | over-confident | -0.1605 | 0.9064 | 0.08 | +0.021 ± 0.00097 | worse | -0.208 ± 0.011 | 7.249e-06 |
| scale0.5 | 0.1261 | 2.376e-04 | 1.994 | 5.316 | 0.4664 | 1.283 | 0.1511 | 0.9861 | 0.00911 | 0.7546 | 292.1 | 0 | 0 | over-confident | -0.1325 | over-confident | -0.3113 | 0.7808 | 0.545 | +0.113 ± 0.0039 | worse | -0.319 ± 0.027 | 8.612e-15 |
| scale0.25 | 0.437 | 2.501e-04 | 1.948 | 5.171 | 0.454 | 1.23 | 0.1714 | 0.9896 | 0.006055 | 0.3943 | 293.6 | 0 | 0 | over-confident | -0.2557 | over-confident | -0.4371 | 0.5825 | 0.915 | +0.424 ± 0.013 | worse | -0.331 ± 0.05 | 4.500e-66 |
| trunc4.5 | 0.01324 | 7.832e-04 | 2.329 | 6.565 | 0.5428 | 1.71 | 0.1065 | 0.9463 | 0.04383 | 0.9856 | 294.9 | 0 | 0 | calibrated | -0.01162 | calibrated | -0.02947 | 0.9903 | 0 | +8.13e-05 ± 0.00024 | no difference | -0.00877 ± 0.0067 | 0 |

### cFMPE 3M, fr3_6d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.01744 | 0.001418 | 2.827 | 10.91 | 0.6548 | 2.783 | 0.08893 | 0.9047 | 0.04649 | 0.9719 | 310.4 | 0 | 0 | calibrated | -0.008835 | calibrated | -0.02737 | 0.9895 | 0 | – | reference | – | 0.005054 |
| scale0.75 | 0.03877 | 7.856e-04 | 2.396 | 8.599 | 0.5525 | 2.183 | 0.1167 | 0.9493 | 0.02046 | 0.9194 | 316.6 | 0 | 0 | over-confident | -0.05865 | over-confident | -0.1582 | 0.9043 | 0.085 | +0.0213 ± 0.0011 | worse | -0.411 ± 0.022 | 7.249e-06 |
| scale0.5 | 0.1325 | 4.838e-04 | 2.081 | 7.095 | 0.4819 | 1.812 | 0.1488 | 0.9735 | 0.008895 | 0.7357 | 311.8 | 0 | 0 | over-confident | -0.1349 | over-confident | -0.3142 | 0.7755 | 0.6 | +0.115 ± 0.0042 | worse | -0.706 ± 0.04 | 8.612e-15 |
| scale0.25 | 0.4446 | 3.979e-04 | 1.856 | 6.587 | 0.4337 | 1.634 | 0.1754 | 0.9846 | 0.00511 | 0.3892 | 310.8 | 0 | 0 | over-confident | -0.2592 | over-confident | -0.4376 | 0.5892 | 0.885 | +0.427 ± 0.014 | worse | -0.855 ± 0.067 | 4.500e-66 |
| trunc4.5 | 0.01739 | 0.0015 | 2.804 | 10.8 | 0.651 | 2.745 | 0.08857 | 0.9066 | 0.04604 | 0.9728 | 312.4 | 0 | 0 | calibrated | -0.009586 | calibrated | -0.02 | 0.9885 | 0 | -4.23e-05 ± 0.00027 | no difference | -0.0217 ± 0.0092 | 0 |

### FMPE α=1 3M, fr3_5d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.001753 | 1.504e-04 | 1.837 | 5.176 | 0.2727 | 0.8081 | 0.1915 | 0.9644 | 0.03152 | 0.9765 | 296.2 | 0 | 0 | calibrated | -0.008872 | calibrated | -0.02421 | 0.9911 | 0 | – | reference | – | 0.005054 |
| scale0.75 | 0.0114 | 9.397e-05 | 1.652 | 4.517 | 0.2453 | 0.6897 | 0.2304 | 0.9845 | 0.0126 | 0.9188 | 302.7 | 0 | 0 | over-confident | -0.06496 | over-confident | -0.1674 | 0.8845 | 0.05 | +0.00964 ± 0.00031 | worse | -0.183 ± 0.0086 | 7.249e-06 |
| scale0.5 | 0.0619 | 5.158e-05 | 1.533 | 4.193 | 0.2265 | 0.6326 | 0.2638 | 0.9905 | 0.006975 | 0.6968 | 295.9 | 0 | 0 | over-confident | -0.1452 | over-confident | -0.3492 | 0.7481 | 0.745 | +0.0601 ± 0.0017 | worse | -0.289 ± 0.019 | 8.612e-15 |
| scale0.25 | 0.2748 | 6.743e-05 | 1.483 | 4.094 | 0.2184 | 0.6184 | 0.2763 | 0.9911 | 0.00644 | 0.2981 | 295.1 | 0 | 0 | over-confident | -0.2653 | over-confident | -0.4563 | 0.5487 | 0.975 | +0.273 ± 0.0073 | worse | -0.291 ± 0.036 | 4.500e-66 |
| trunc4.5 | 0.001822 | 1.504e-04 | 1.828 | 5.149 | 0.2716 | 0.8017 | 0.1929 | 0.9665 | 0.02952 | 0.9761 | 295.7 | 0 | 0 | calibrated | -0.009925 | over-confident | -0.03026 | 0.9901 | 0 | +6.82e-05 ± 5.5e-05 | no difference | -0.0138 ± 0.0049 | 0 |

### cFMPE 3M, fr3_5d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.002291 | 2.944e-04 | 2.07 | 7.522 | 0.3003 | 1.268 | 0.1733 | 0.9493 | 0.03374 | 0.9735 | 295.6 | 0 | 0 | calibrated | -0.009474 | over-confident | -0.06421 | 0.989 | 0 | – | reference | – | 0.005054 |
| scale0.75 | 0.01181 | 1.426e-04 | 1.755 | 6.072 | 0.2518 | 0.9848 | 0.2252 | 0.9767 | 0.01401 | 0.9125 | 302.9 | 0 | 0 | over-confident | -0.06669 | over-confident | -0.1792 | 0.8835 | 0.035 | +0.00952 ± 0.00032 | worse | -0.297 ± 0.013 | 7.249e-06 |
| scale0.5 | 0.06217 | 8.962e-05 | 1.525 | 5.192 | 0.2167 | 0.7869 | 0.2805 | 0.9875 | 0.00707 | 0.6894 | 296.7 | 0 | 0 | over-confident | -0.1466 | over-confident | -0.3576 | 0.741 | 0.76 | +0.0599 ± 0.0017 | worse | -0.504 ± 0.026 | 8.612e-15 |
| scale0.25 | 0.2752 | 6.972e-05 | 1.395 | 4.825 | 0.1971 | 0.6901 | 0.3186 | 0.9896 | 0.006555 | 0.2944 | 295.4 | 0 | 0 | over-confident | -0.2677 | over-confident | -0.47 | 0.5449 | 0.98 | +0.273 ± 0.0075 | worse | -0.586 ± 0.044 | 4.500e-66 |
| trunc4.5 | 0.002269 | 2.767e-04 | 2.063 | 7.453 | 0.2978 | 1.261 | 0.1752 | 0.9512 | 0.03232 | 0.9737 | 296.6 | 0 | 0 | calibrated | -0.01038 | over-confident | -0.04158 | 0.9883 | 0 | -2.19e-05 ± 6e-05 | no difference | -0.00822 ± 0.0065 | 0 |

Tail stress test: x(0) drawn with norm > 4.5, euler:64.

| checkpoint | draws | P(norm x(0) > r) at scale 1 | non-finite | rate | finite, any joint >10 rad |
|---|---|---|---|---|---|
| fr3_6d_fmpe_e300_s0 | 500000 | 0.005 | 0 | 0 | 13 |
| fr3_5d_fmpe_e300_s0 | 500000 | 0.005 | 0 | 0 | 4 |

**Selection (pre-registered rule)**, written to fr3_task2_part2_selection.json:

| model | task | chosen (Err_post) | best success 1 mm/1° | run on test |
|---|---|---|---|---|
| FMPE α=1 3M | fr3_6d | scale1.0 | scale0.25 | scale0.25 |
| cFMPE 3M | fr3_6d | scale1.0 | scale0.25 | scale0.25 |
| FMPE α=1 3M | fr3_5d | scale1.0 | scale0.25 | scale0.25 |
| cFMPE 3M | fr3_5d | scale1.0 | scale0.25 | scale0.25 |
