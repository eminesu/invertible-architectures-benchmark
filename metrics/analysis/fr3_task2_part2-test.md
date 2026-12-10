## Part 2, test: chosen latent settings at euler:64, evaluation seed 0

### FMPE α=1 3M, fr3_6d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.01319 | 0.001164 | 2.443 | 6.822 | 0.5689 | 1.715 | 0.09892 | 0.9406 | 0.04845 | 0.9859 | 310.6 | 0 | 0 | calibrated | -0.006992 | calibrated | -0.006474 | 0.9939 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.4438 | 2.926e-04 | 2.011 | 5.542 | 0.4599 | 1.226 | 0.1508 | 0.9851 | 0.008609 | 0.4052 | 296.2 | 0 | 0 | over-confident | -0.2578 | over-confident | -0.4407 | 0.5871 | 0.898 | +0.431 ± 0.0061 | worse | -0.324 ± 0.024 | 4.500e-66 |

### FMPE α=1 3M, fr3_6d, seed 1

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.01303 | 0.001155 | 2.425 | 6.795 | 0.5629 | 1.7 | 0.09962 | 0.9404 | 0.04855 | 0.9858 | 298.1 | 0 | 0 | calibrated | -0.008113 | calibrated | -0.004211 | 0.9927 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.4458 | 3.664e-04 | 1.964 | 5.422 | 0.4606 | 1.223 | 0.1588 | 0.9855 | 0.008483 | 0.4074 | 298.6 | 0 | 0 | over-confident | -0.2608 | over-confident | -0.4402 | 0.5808 | 0.889 | +0.433 ± 0.0061 | worse | -0.367 ± 0.024 | 4.500e-66 |

### FMPE α=1 3M, fr3_6d, seed 2

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.01291 | 0.00116 | 2.438 | 6.768 | 0.5683 | 1.737 | 0.09924 | 0.9406 | 0.04836 | 0.986 | 302.4 | 0 | 0 | calibrated | -0.006654 | calibrated | -0.006211 | 0.9934 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.4416 | 4.090e-04 | 1.996 | 5.339 | 0.4627 | 1.253 | 0.1559 | 0.9841 | 0.008625 | 0.4075 | 298.3 | 0 | 0 | over-confident | -0.2571 | over-confident | -0.4377 | 0.5872 | 0.893 | +0.429 ± 0.0061 | worse | -0.348 ± 0.024 | 4.500e-66 |

FMPE α=1 3M, fr3_6d: mean ± standard deviation over the 3 seeds

| setting | Err_post | pos. median (mm) | success 1 mm/1° | joint-limit viol. | coverage |
|---|---|---|---|---|---|
| scale1.0 | 0.01304 ± 0.00014 | 2.435 ± 0.0093 | 0.09926 ± 0.00035 | 0.04845 ± 9.8e-05 | 0.9859 ± 0.0001 |
| scale0.25 | 0.4437 ± 0.0021 | 1.991 ± 0.024 | 0.1552 ± 0.0041 | 0.008572 ± 7.8e-05 | 0.4067 ± 0.0013 |

### cFMPE 3M, fr3_6d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.01824 | 0.002374 | 3.035 | 11.31 | 0.6888 | 2.761 | 0.07894 | 0.8945 | 0.05311 | 0.9751 | 311.5 | 0 | 0 | calibrated | -0.008571 | over-confident | -0.04211 | 0.992 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.4563 | 3.910e-04 | 2.034 | 6.882 | 0.4643 | 1.614 | 0.1718 | 0.975 | 0.0079 | 0.396 | 314.3 | 0 | 0 | over-confident | -0.2583 | over-confident | -0.4423 | 0.5824 | 0.904 | +0.438 ± 0.0062 | worse | -0.892 ± 0.03 | 4.500e-66 |

### FMPE α=1 3M, fr3_5d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.001661 | 1.605e-04 | 1.893 | 5.447 | 0.2759 | 0.828 | 0.1817 | 0.9608 | 0.03369 | 0.9777 | 294.2 | 0 | 0 | calibrated | -0.005857 | calibrated | -0.01679 | 0.9912 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.2788 | 4.843e-05 | 1.497 | 4.237 | 0.222 | 0.6264 | 0.278 | 0.9875 | 0.007689 | 0.3018 | 298.7 | 0 | 0 | over-confident | -0.271 | over-confident | -0.466 | 0.5374 | 0.978 | +0.277 ± 0.0033 | worse | -0.326 ± 0.018 | 4.500e-66 |

### FMPE α=1 3M, fr3_5d, seed 1

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.001654 | 1.274e-04 | 1.894 | 5.365 | 0.2755 | 0.8142 | 0.1799 | 0.9616 | 0.0332 | 0.9776 | 294.7 | 0 | 0 | calibrated | -0.00615 | calibrated | -0.01516 | 0.9903 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.2791 | 4.899e-05 | 1.538 | 4.202 | 0.2171 | 0.6098 | 0.2664 | 0.9892 | 0.00694 | 0.3012 | 298.8 | 0 | 0 | over-confident | -0.2712 | over-confident | -0.4669 | 0.5342 | 0.977 | +0.277 ± 0.0033 | worse | -0.294 ± 0.018 | 4.500e-66 |

### FMPE α=1 3M, fr3_5d, seed 2

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.001717 | 1.326e-04 | 1.922 | 5.54 | 0.279 | 0.8428 | 0.1774 | 0.9597 | 0.03453 | 0.9775 | 295.2 | 0 | 0 | calibrated | -0.005474 | calibrated | -0.01711 | 0.99 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.28 | 5.455e-05 | 1.534 | 4.421 | 0.2209 | 0.619 | 0.2732 | 0.9881 | 0.007584 | 0.3007 | 298 | 0 | 0 | over-confident | -0.2704 | over-confident | -0.4668 | 0.5368 | 0.979 | +0.278 ± 0.0033 | worse | -0.296 ± 0.019 | 4.500e-66 |

FMPE α=1 3M, fr3_5d: mean ± standard deviation over the 3 seeds

| setting | Err_post | pos. median (mm) | success 1 mm/1° | joint-limit viol. | coverage |
|---|---|---|---|---|---|
| scale1.0 | 0.001677 ± 3.5e-05 | 1.903 ± 0.017 | 0.1797 ± 0.0021 | 0.03381 ± 0.00068 | 0.9776 ± 7.2e-05 |
| scale0.25 | 0.2793 ± 0.00063 | 1.523 ± 0.023 | 0.2725 ± 0.0058 | 0.007404 ± 0.00041 | 0.3012 ± 0.00056 |

### cFMPE 3M, fr3_5d, seed 0

| setting | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | marginal calib. | signed err. | joint calib. | signed err. | spread / GT | too narrow | Δ Err_post vs 1.0 (paired) | verdict | Δ median pos. vs 1.0 | P(norm x(0) > 4.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scale1.0 | 0.00229 | 3.295e-04 | 2.158 | 7.902 | 0.3099 | 1.28 | 0.1649 | 0.944 | 0.03611 | 0.9744 | 296.4 | 0 | 0 | calibrated | -0.007391 | calibrated | -0.01632 | 0.9902 | 0 | – | reference | – | 0.005054 |
| scale0.25 | 0.2825 | 5.659e-05 | 1.416 | 4.814 | 0.2038 | 0.7446 | 0.3135 | 0.9861 | 0.007067 | 0.2998 | 298.6 | 0 | 0 | over-confident | -0.2731 | over-confident | -0.4683 | 0.5341 | 0.972 | +0.28 ± 0.0034 | worse | -0.654 ± 0.021 | 4.500e-66 |
