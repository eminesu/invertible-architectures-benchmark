## Part 3b, test: fine-tuned on new data vs checkpoint, euler:64, evaluation seed 0

"before" is the checkpoint's Part 1 test result: same solver, same machine, same poses and x(0) draws. Differences are after − before, per pose, mean ± standard error; criterion: tie if |Δ mean Err_post| < 5e-4. Sampling time per sample does not change; the extra cost is the one-off fine-tuning time (lr-0 fill epoch included, data rebuild not; drawing the new data included).

### fr3_6d: 20 epoch(s), start lr 0.0001, new data every epoch (passed on validation)

| model | seed | state | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | before | 0.01319 | 0.001164 | 2.443 | 6.822 | 0.5689 | 1.715 | 0.09892 | 0.9406 | 0.04845 | 0.9859 | 310.6 | 0 | 0 |
| FMPE α=1 3M | 0 | after | 0.01229 | 0.001402 | 2.414 | 6.78 | 0.5636 | 1.767 | 0.1013 | 0.9359 | 0.05315 | 0.9873 | 294.3 | 0 | 0 |
| FMPE α=1 3M | 1 | before | 0.01303 | 0.001155 | 2.425 | 6.795 | 0.5629 | 1.7 | 0.09962 | 0.9404 | 0.04855 | 0.9858 | 298.1 | 0 | 0 |
| FMPE α=1 3M | 1 | after | 0.01207 | 0.001394 | 2.386 | 6.767 | 0.5599 | 1.739 | 0.1034 | 0.9357 | 0.05353 | 0.9871 | 301.1 | 0 | 0 |
| FMPE α=1 3M | 2 | before | 0.01291 | 0.00116 | 2.438 | 6.768 | 0.5683 | 1.737 | 0.09924 | 0.9406 | 0.04836 | 0.986 | 302.4 | 0 | 0 |
| FMPE α=1 3M | 2 | after | 0.01215 | 0.001464 | 2.4 | 6.768 | 0.5639 | 1.779 | 0.1035 | 0.9352 | 0.05368 | 0.9873 | 301.6 | 0 | 0 |
| cFMPE 3M | 0 | before | 0.01824 | 0.002374 | 3.035 | 11.31 | 0.6888 | 2.761 | 0.07894 | 0.8945 | 0.05311 | 0.9751 | 311.5 | 0 | 0 |
| cFMPE 3M | 0 | after | 0.01679 | 0.002876 | 2.985 | 11.56 | 0.6873 | 2.869 | 0.08216 | 0.8862 | 0.06244 | 0.9785 | 319.9 | 0 | 0 |

| model | seed | Δ mean Err_post | criterion | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict | val loss before | val loss after | fine-tune time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | -9.062e-04 | better | -0.000906 ± 0.00011 | better | -0.0302 ± 0.007 | better | -0.00395 ± 0.0019 | better | 3.201 | 3.192 | 505.2 |
| FMPE α=1 3M | 1 | -9.534e-04 | better | -0.000953 ± 0.00011 | better | -0.0434 ± 0.007 | better | -0.00185 ± 0.0018 | no difference | 3.196 | 3.187 | 505.8 |
| FMPE α=1 3M | 2 | -7.612e-04 | better | -0.000761 ± 0.00011 | better | -0.0319 ± 0.0074 | better | -0.00147 ± 0.0019 | no difference | 3.202 | 3.192 | 505.5 |
| cFMPE 3M | 0 | -0.001447 | better | -0.00145 ± 0.00019 | better | -0.0383 ± 0.0095 | better | +0.00363 ± 0.0031 | no difference | 2.369 | 2.349 | 516.9 |

FMPE α=1 3M, fr3_6d: mean ± standard deviation over the 3 seeds

| state | Err_post | pos. median (mm) | success 1 mm/1° | joint-limit viol. | coverage |
|---|---|---|---|---|---|
| before | 0.01304 ± 0.00014 | 2.435 ± 0.0093 | 0.09926 ± 0.00035 | 0.04845 ± 9.8e-05 | 0.9859 ± 0.0001 |
| after | 0.01217 ± 0.00011 | 2.4 ± 0.014 | 0.1027 ± 0.0012 | 0.05346 ± 0.00027 | 0.9872 ± 0.00013 |

### fr3_5d: 20 epoch(s), start lr 0.0001, new data every epoch (passed on validation)

| model | seed | state | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | before | 0.001661 | 1.605e-04 | 1.893 | 5.447 | 0.2759 | 0.828 | 0.1817 | 0.9608 | 0.03369 | 0.9777 | 294.2 | 0 | 0 |
| FMPE α=1 3M | 0 | after | 0.001572 | 1.616e-04 | 1.863 | 5.393 | 0.2739 | 0.8289 | 0.186 | 0.9578 | 0.03676 | 0.9786 | 297 | 0 | 0 |
| FMPE α=1 3M | 1 | before | 0.001654 | 1.274e-04 | 1.894 | 5.365 | 0.2755 | 0.8142 | 0.1799 | 0.9616 | 0.0332 | 0.9776 | 294.7 | 0 | 0 |
| FMPE α=1 3M | 1 | after | 0.001557 | 1.509e-04 | 1.856 | 5.309 | 0.2716 | 0.8173 | 0.1872 | 0.9585 | 0.03633 | 0.9786 | 302.2 | 0 | 0 |
| FMPE α=1 3M | 2 | before | 0.001717 | 1.326e-04 | 1.922 | 5.54 | 0.279 | 0.8428 | 0.1774 | 0.9597 | 0.03453 | 0.9775 | 295.2 | 0 | 0 |
| FMPE α=1 3M | 2 | after | 0.001599 | 1.572e-04 | 1.882 | 5.468 | 0.2738 | 0.8488 | 0.1845 | 0.9565 | 0.03776 | 0.9785 | 301.6 | 0 | 0 |
| cFMPE 3M | 0 | before | 0.00229 | 3.295e-04 | 2.158 | 7.902 | 0.3099 | 1.28 | 0.1649 | 0.944 | 0.03611 | 0.9744 | 296.4 | 0 | 0 |
| cFMPE 3M | 0 | after | 0.002098 | 3.742e-04 | 2.126 | 7.966 | 0.3074 | 1.314 | 0.1691 | 0.9385 | 0.04175 | 0.9761 | 303.4 | 0 | 0 |

| model | seed | Δ mean Err_post | criterion | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict | val loss before | val loss after | fine-tune time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | -8.988e-05 | tie | -8.99e-05 ± 1.7e-05 | better | -0.0291 ± 0.0048 | better | -0.0019 ± 0.00077 | better | 4.511 | 4.508 | 505.9 |
| FMPE α=1 3M | 1 | -9.620e-05 | tie | -9.62e-05 ± 1.7e-05 | better | -0.0428 ± 0.0045 | better | -0.00402 ± 0.00072 | better | 4.507 | 4.505 | 501.5 |
| FMPE α=1 3M | 2 | -1.179e-04 | tie | -0.000118 ± 2e-05 | better | -0.0429 ± 0.005 | better | -0.00523 ± 0.00081 | better | 4.513 | 4.508 | 502.8 |
| cFMPE 3M | 0 | -1.920e-04 | tie | -0.000192 ± 3e-05 | better | -0.0303 ± 0.0064 | better | -0.000975 ± 0.001 | no difference | 3.811 | 3.8 | 510.7 |

FMPE α=1 3M, fr3_5d: mean ± standard deviation over the 3 seeds

| state | Err_post | pos. median (mm) | success 1 mm/1° | joint-limit viol. | coverage |
|---|---|---|---|---|---|
| before | 0.001677 ± 3.5e-05 | 1.903 ± 0.017 | 0.1797 ± 0.0021 | 0.03381 ± 0.00068 | 0.9776 ± 7.2e-05 |
| after | 0.001576 ± 2.1e-05 | 1.867 ± 0.013 | 0.1859 ± 0.0014 | 0.03695 ± 0.00073 | 0.9786 ± 7.4e-05 |
