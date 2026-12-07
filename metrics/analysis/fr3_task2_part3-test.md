## Part 3, test: fine-tuned vs checkpoint, euler:64, evaluation seed 0

"before" is the checkpoint's Part 1 test result: same solver, same machine, same poses and x(0) draws. Differences are after − before, per pose, mean ± standard error; criterion: tie if |Δ mean Err_post| < 5e-4. Sampling time per sample does not change; the extra cost is the one-off fine-tuning time (lr-0 fill epoch included, data rebuild not).

### fr3_6d: 1 epoch(s), start lr 1e-05 (on validation it does not beat the checkpoint)

| model | seed | state | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | before | 0.01319 | 0.001164 | 2.443 | 6.822 | 0.5689 | 1.715 | 0.09892 | 0.9406 | 0.04845 | 0.9859 | 310.6 | 0 | 0 |
| FMPE α=1 3M | 0 | after | 0.0132 | 0.001202 | 2.481 | 6.889 | 0.5765 | 1.733 | 0.09486 | 0.9401 | 0.0486 | 0.986 | 293.9 | 0 | 0 |
| FMPE α=1 3M | 1 | before | 0.01303 | 0.001155 | 2.425 | 6.795 | 0.5629 | 1.7 | 0.09962 | 0.9404 | 0.04855 | 0.9858 | 298.1 | 0 | 0 |
| FMPE α=1 3M | 1 | after | 0.013 | 0.001187 | 2.455 | 6.862 | 0.5726 | 1.715 | 0.09599 | 0.9398 | 0.04886 | 0.9859 | 298.1 | 0 | 0 |
| FMPE α=1 3M | 2 | before | 0.01291 | 0.00116 | 2.438 | 6.768 | 0.5683 | 1.737 | 0.09924 | 0.9406 | 0.04836 | 0.986 | 302.4 | 0 | 0 |
| FMPE α=1 3M | 2 | after | 0.01294 | 0.001134 | 2.475 | 6.845 | 0.5774 | 1.754 | 0.09509 | 0.9398 | 0.0486 | 0.9859 | 298.8 | 0 | 0 |
| cFMPE 3M | 0 | before | 0.01824 | 0.002374 | 3.035 | 11.31 | 0.6888 | 2.761 | 0.07894 | 0.8945 | 0.05311 | 0.9751 | 311.5 | 0 | 0 |
| cFMPE 3M | 0 | after | 0.01832 | 0.002331 | 3.061 | 11.36 | 0.6946 | 2.77 | 0.07678 | 0.8938 | 0.05328 | 0.9751 | 313.9 | 0 | 0 |

| model | seed | Δ mean Err_post | criterion | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict | val loss before | val loss after | fine-tune time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | 7.710e-06 | tie | +7.71e-06 ± 3.3e-05 | no difference | +0.0391 ± 0.0044 | worse | +0.00922 ± 0.0012 | worse | 3.201 | 3.202 | 42.11 |
| FMPE α=1 3M | 1 | -2.720e-05 | tie | -2.72e-05 ± 3e-05 | no difference | +0.0301 ± 0.0044 | worse | +0.00974 ± 0.0012 | worse | 3.196 | 3.196 | 39.21 |
| FMPE α=1 3M | 2 | 2.865e-05 | tie | +2.86e-05 ± 2.8e-05 | no difference | +0.04 ± 0.0041 | worse | +0.0101 ± 0.0012 | worse | 3.202 | 3.202 | 39.09 |
| cFMPE 3M | 0 | 8.127e-05 | tie | +8.13e-05 ± 4e-05 | worse | +0.0269 ± 0.0051 | worse | +0.00716 ± 0.0011 | worse | 2.369 | 2.37 | 39.61 |

FMPE α=1 3M, fr3_6d: mean ± standard deviation over the 3 seeds

| state | Err_post | pos. median (mm) | success 1 mm/1° | joint-limit viol. | coverage |
|---|---|---|---|---|---|
| before | 0.01304 ± 0.00014 | 2.435 ± 0.0093 | 0.09926 ± 0.00035 | 0.04845 ± 9.8e-05 | 0.9859 ± 0.0001 |
| after | 0.01305 ± 0.00014 | 2.47 ± 0.014 | 0.09531 ± 0.0006 | 0.04868 ± 0.00015 | 0.9859 ± 5.7e-05 |

### fr3_5d: 1 epoch(s), start lr 1e-05 (on validation it does not beat the checkpoint)

| model | seed | state | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | before | 0.001661 | 1.605e-04 | 1.893 | 5.447 | 0.2759 | 0.828 | 0.1817 | 0.9608 | 0.03369 | 0.9777 | 294.2 | 0 | 0 |
| FMPE α=1 3M | 0 | after | 0.001661 | 1.581e-04 | 1.926 | 5.521 | 0.2812 | 0.837 | 0.1746 | 0.9605 | 0.03379 | 0.9777 | 295.8 | 0 | 0 |
| FMPE α=1 3M | 1 | before | 0.001654 | 1.274e-04 | 1.894 | 5.365 | 0.2755 | 0.8142 | 0.1799 | 0.9616 | 0.0332 | 0.9776 | 294.7 | 0 | 0 |
| FMPE α=1 3M | 1 | after | 0.001643 | 1.388e-04 | 1.927 | 5.448 | 0.2799 | 0.8259 | 0.174 | 0.9612 | 0.03342 | 0.9777 | 298.1 | 0 | 0 |
| FMPE α=1 3M | 2 | before | 0.001717 | 1.326e-04 | 1.922 | 5.54 | 0.279 | 0.8428 | 0.1774 | 0.9597 | 0.03453 | 0.9775 | 295.2 | 0 | 0 |
| FMPE α=1 3M | 2 | after | 0.001707 | 1.348e-04 | 1.957 | 5.62 | 0.2836 | 0.8558 | 0.1704 | 0.9593 | 0.03464 | 0.9777 | 297.4 | 0 | 0 |
| cFMPE 3M | 0 | before | 0.00229 | 3.295e-04 | 2.158 | 7.902 | 0.3099 | 1.28 | 0.1649 | 0.944 | 0.03611 | 0.9744 | 296.4 | 0 | 0 |
| cFMPE 3M | 0 | after | 0.002298 | 3.340e-04 | 2.186 | 7.956 | 0.314 | 1.287 | 0.1602 | 0.9438 | 0.03598 | 0.9743 | 297.4 | 0 | 0 |

| model | seed | Δ mean Err_post | criterion | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict | val loss before | val loss after | fine-tune time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMPE α=1 3M | 0 | -2.746e-08 | tie | -2.75e-08 ± 4.6e-06 | no difference | +0.0341 ± 0.0031 | worse | +0.00525 ± 0.00055 | worse | 4.511 | 4.511 | 40.06 |
| FMPE α=1 3M | 1 | -1.017e-05 | tie | -1.02e-05 ± 5.4e-06 | no difference | +0.0346 ± 0.003 | worse | +0.0044 ± 0.00049 | worse | 4.507 | 4.508 | 39.03 |
| FMPE α=1 3M | 2 | -9.653e-06 | tie | -9.65e-06 ± 4.9e-06 | no difference | +0.0375 ± 0.003 | worse | +0.00487 ± 0.00048 | worse | 4.513 | 4.514 | 39.01 |
| cFMPE 3M | 0 | 7.979e-06 | tie | +7.98e-06 ± 7.7e-06 | no difference | +0.0293 ± 0.004 | worse | +0.00403 ± 0.00059 | worse | 3.811 | 3.811 | 39.14 |

FMPE α=1 3M, fr3_5d: mean ± standard deviation over the 3 seeds

| state | Err_post | pos. median (mm) | success 1 mm/1° | joint-limit viol. | coverage |
|---|---|---|---|---|---|
| before | 0.001677 ± 3.5e-05 | 1.903 ± 0.017 | 0.1797 ± 0.0021 | 0.03381 ± 0.00068 | 0.9776 ± 7.2e-05 |
| after | 0.001671 ± 3.3e-05 | 1.937 ± 0.017 | 0.173 ± 0.0023 | 0.03395 ± 0.00063 | 0.9777 ± 4e-05 |
