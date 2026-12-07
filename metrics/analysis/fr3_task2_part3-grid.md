## Part 3, validation: fine-tuning grid on the FMPE seed-0 checkpoints, euler:64, evaluation seed 0

Fine-tuning (experiments/finetune_fmpe.py): Adam, 1 epoch at lr 0 (fills its state; weights unchanged), then cosine from the start lr to 0; the run's loss, data, batch, weight decay and clip. "val loss" is the flow-matching loss on the run's 20k validation pairs with the training script's fixed noise. "checkpoint" is the Part 1 validation result. Differences are fine-tuned − checkpoint, per pose, mean ± standard error.

### FMPE α=1 3M, fr3_6d, seed 0

| run | epochs | start lr | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | val loss before | val loss after | fine-tune time (s) | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| checkpoint | – | – | 0.01316 | 7.416e-04 | 2.332 | 6.605 | 0.542 | 1.713 | 0.1054 | 0.9464 | 0.04338 | 0.9855 | 289.9 | 0 | 0 | – | – | – | – | reference | – | – | – | – |
| fr3_6d_fmpe_e300_s0_ft1e_lr1e-05 | 1 | 1e-05 | 0.01309 | 6.545e-04 | 2.37 | 6.706 | 0.5533 | 1.717 | 0.1021 | 0.9464 | 0.04344 | 0.9853 | 303.8 | 0 | 0 | 3.201 | 3.202 | 42.11 | -7.36e-05 ± 5.4e-05 | no difference | +0.0396 ± 0.0092 | worse | +0.0121 ± 0.0024 | worse |
| fr3_6d_fmpe_e300_s0_ft1e_lr0.0001 | 1 | 0.0001 | 0.01352 | 8.190e-04 | 2.559 | 7.178 | 0.6048 | 1.86 | 0.08632 | 0.9446 | 0.04376 | 0.985 | 300.2 | 0 | 0 | 3.201 | 3.207 | 39.58 | +0.000361 ± 0.00016 | worse | +0.229 ± 0.023 | worse | +0.0669 ± 0.0058 | worse |
| fr3_6d_fmpe_e300_s0_ft5e_lr1e-05 | 5 | 1e-05 | 0.01318 | 7.684e-04 | 2.349 | 6.647 | 0.5469 | 1.725 | 0.103 | 0.9465 | 0.04376 | 0.9853 | 302.1 | 0 | 0 | 3.201 | 3.201 | 118.1 | +1.64e-05 ± 7.7e-05 | no difference | +0.0116 ± 0.0094 | no difference | +0.0066 ± 0.0021 | worse |
| fr3_6d_fmpe_e300_s0_ft5e_lr0.0001 | 5 | 0.0001 | 0.01342 | 7.192e-04 | 2.451 | 6.85 | 0.5647 | 1.82 | 0.09347 | 0.9448 | 0.04395 | 0.9855 | 302.1 | 0 | 0 | 3.201 | 3.207 | 118.5 | +0.000259 ± 0.00014 | no difference | +0.107 ± 0.019 | worse | +0.0288 ± 0.0048 | worse |
| fr3_6d_fmpe_e300_s0_ft20e_lr1e-05 | 20 | 1e-05 | 0.01315 | 8.485e-04 | 2.331 | 6.587 | 0.5374 | 1.706 | 0.1067 | 0.9463 | 0.04398 | 0.9856 | 304.6 | 0 | 0 | 3.201 | 3.201 | 413.2 | -6.12e-06 ± 5.7e-05 | no difference | -0.005 ± 0.0085 | no difference | -0.00352 ± 0.0024 | no difference |
| fr3_6d_fmpe_e300_s0_ft20e_lr0.0001 | 20 | 0.0001 | 0.01316 | 7.355e-04 | 2.325 | 6.587 | 0.5405 | 1.753 | 0.1068 | 0.9459 | 0.04385 | 0.9853 | 304.5 | 0 | 0 | 3.201 | 3.202 | 413.9 | +5.72e-07 ± 0.00015 | no difference | -0.00129 ± 0.014 | no difference | +0.00376 ± 0.0037 | no difference |

### FMPE α=1 3M, fr3_5d, seed 0

| run | epochs | start lr | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | val loss before | val loss after | fine-tune time (s) | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| checkpoint | – | – | 0.001753 | 1.504e-04 | 1.837 | 5.176 | 0.2727 | 0.8081 | 0.1915 | 0.9644 | 0.03152 | 0.9765 | 296.2 | 0 | 0 | – | – | – | – | reference | – | – | – | – |
| fr3_5d_fmpe_e300_s0_ft1e_lr1e-05 | 1 | 1e-05 | 0.001751 | 1.374e-04 | 1.866 | 5.256 | 0.2771 | 0.8173 | 0.1856 | 0.9641 | 0.03184 | 0.9765 | 300 | 0 | 0 | 4.511 | 4.511 | 40.06 | -2.48e-06 ± 1.1e-05 | no difference | +0.0266 ± 0.0067 | worse | +0.00421 ± 0.0011 | worse |
| fr3_5d_fmpe_e300_s0_ft1e_lr0.0001 | 1 | 0.0001 | 0.001815 | 1.523e-04 | 1.987 | 5.576 | 0.3026 | 0.893 | 0.1642 | 0.9625 | 0.03293 | 0.9764 | 299.5 | 0 | 0 | 4.511 | 4.518 | 39.34 | +6.2e-05 ± 2.8e-05 | worse | +0.15 ± 0.015 | worse | +0.0315 ± 0.0025 | worse |
| fr3_5d_fmpe_e300_s0_ft5e_lr1e-05 | 5 | 1e-05 | 0.001755 | 1.409e-04 | 1.85 | 5.205 | 0.2754 | 0.8163 | 0.1877 | 0.9645 | 0.03141 | 0.9765 | 301.5 | 0 | 0 | 4.511 | 4.511 | 117.6 | +1.14e-06 ± 1e-05 | no difference | +0.0151 ± 0.0057 | worse | +0.00283 ± 0.00085 | worse |
| fr3_5d_fmpe_e300_s0_ft5e_lr0.0001 | 5 | 0.0001 | 0.001794 | 1.946e-04 | 1.87 | 5.247 | 0.281 | 0.8528 | 0.1845 | 0.9639 | 0.03167 | 0.9767 | 301.8 | 0 | 0 | 4.511 | 4.515 | 118 | +4.07e-05 ± 2.2e-05 | no difference | +0.0332 ± 0.011 | worse | +0.00894 ± 0.0018 | worse |
| fr3_5d_fmpe_e300_s0_ft20e_lr1e-05 | 20 | 1e-05 | 0.001759 | 1.351e-04 | 1.834 | 5.153 | 0.273 | 0.8047 | 0.1918 | 0.9644 | 0.03141 | 0.9764 | 304.2 | 0 | 0 | 4.511 | 4.51 | 411.9 | +5.56e-06 ± 9.1e-06 | no difference | -0.0022 ± 0.005 | no difference | +0.000603 ± 0.00078 | no difference |
| fr3_5d_fmpe_e300_s0_ft20e_lr0.0001 | 20 | 0.0001 | 0.001781 | 1.176e-04 | 1.828 | 5.095 | 0.2727 | 0.8114 | 0.1944 | 0.9643 | 0.03204 | 0.9764 | 304.4 | 0 | 0 | 4.511 | 4.511 | 412.8 | +2.8e-05 ± 2e-05 | no difference | -0.0156 ± 0.01 | no difference | +0.00115 ± 0.0017 | no difference |

**Selection (pre-registered rule)**, written to fr3_task2_part3_selection.json:

| task | epochs | start lr | Δ Err_post vs checkpoint (paired) | beats the checkpoint |
|---|---|---|---|---|
| fr3_6d | 1 | 1e-05 | -7.36e-05 ± 5.4e-05 | no |
| fr3_5d | 1 | 1e-05 | -2.48e-06 ± 1.1e-05 | no |
