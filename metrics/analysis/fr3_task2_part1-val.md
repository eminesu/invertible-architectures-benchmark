## Part 1, val: Euler × 64 vs midpoint × 32 (both 64 NFE), evaluation seed 0

| model | task | seed | solver | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | fr3_6d | 0 | euler:64 | 0.01316 | 7.416e-04 | 2.332 | 6.605 | 0.542 | 1.713 | 0.1054 | 0.9464 | 0.04338 | 0.9855 | 289.9 | 0 | 0 |
| FMPE α=1 3M | fr3_6d | 0 | midpoint:32 | 0.01294 | 6.698e-04 | 2.985 | 7.867 | 0.6674 | 1.948 | 0.0561 | 0.9356 | 0.04794 | 0.9863 | 293.9 | 0 | 0 |
| cFMPE 3M | fr3_6d | 0 | euler:64 | 0.01744 | 0.001418 | 2.827 | 10.91 | 0.6548 | 2.783 | 0.08893 | 0.9047 | 0.04649 | 0.9719 | 310.4 | 0 | 0 |
| cFMPE 3M | fr3_6d | 0 | midpoint:32 | 0.01726 | 0.001478 | 3.406 | 12.19 | 0.7666 | 3.026 | 0.05104 | 0.8835 | 0.05097 | 0.9732 | 311.5 | 0 | 0 |
| FMPE α=1 3M | fr3_5d | 0 | euler:64 | 0.001753 | 1.504e-04 | 1.837 | 5.176 | 0.2727 | 0.8081 | 0.1915 | 0.9644 | 0.03152 | 0.9765 | 296.2 | 0 | 0 |
| FMPE α=1 3M | fr3_5d | 0 | midpoint:32 | 0.001681 | 1.375e-04 | 2.342 | 6.254 | 0.3421 | 0.9377 | 0.1093 | 0.9566 | 0.03848 | 0.9778 | 296.1 | 0 | 0 |
| cFMPE 3M | fr3_5d | 0 | euler:64 | 0.002291 | 2.944e-04 | 2.07 | 7.522 | 0.3003 | 1.268 | 0.1733 | 0.9493 | 0.03374 | 0.9735 | 295.6 | 0 | 0 |
| cFMPE 3M | fr3_5d | 0 | midpoint:32 | 0.002226 | 2.806e-04 | 2.517 | 8.465 | 0.361 | 1.429 | 0.1106 | 0.9367 | 0.03952 | 0.9746 | 295.1 | 0 | 0 |

Midpoint − Euler. Criterion: tie if |Δ mean Err_post| < 5e-4. Paired: per-pose mean ± standard error; counts beyond 2 standard errors. Time: midpoint / Euler.

| model | task | seed | Δ mean Err_post | criterion | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict | time ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | fr3_6d | 0 | -2.148e-04 | tie | -0.000215 ± 5.2e-05 | better | +0.657 ± 0.03 | worse | +0.125 ± 0.0041 | worse | 1.014 |
| cFMPE 3M | fr3_6d | 0 | -1.781e-04 | tie | -0.000178 ± 4.8e-05 | better | +0.582 ± 0.027 | worse | +0.118 ± 0.004 | worse | 1.004 |
| FMPE α=1 3M | fr3_5d | 0 | -7.201e-05 | tie | -7.2e-05 ± 1.2e-05 | better | +0.527 ± 0.021 | worse | +0.0697 ± 0.0024 | worse | 0.9996 |
| cFMPE 3M | fr3_5d | 0 | -6.497e-05 | tie | -6.5e-05 ± 1.3e-05 | better | +0.452 ± 0.02 | worse | +0.0654 ± 0.0029 | worse | 0.9984 |

Reproduction: Task 1 Euler × 64 (Eminesu, RTX 3060 Laptop) vs the re-run here.

| checkpoint | Err_post Task 1 | Err_post here | same poses | largest per-pose Δ Err_post | same gt_sha256 | s per 10⁶ Task 1 | s per 10⁶ here |
|---|---|---|---|---|---|---|---|
| fr3_6d_fmpe_e300_s0 | 0.01282 | 0.01316 | yes | 0.01513 | yes | 103.4 | 289.9 |
| fr3_6d_cfmpe_e300_s0 | 0.01712 | 0.01744 | yes | 0.01276 | yes | 114 | 310.4 |
| fr3_5d_fmpe_e300_s0 | 0.001761 | 0.001753 | yes | 0.003058 | yes | 104 | 296.2 |
| fr3_5d_cfmpe_e300_s0 | 0.002233 | 0.002291 | yes | 0.002718 | yes | 109.4 | 295.6 |
