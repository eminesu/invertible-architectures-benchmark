## Part 3b, validation: fine-tuning on new data, FMPE seed-0 checkpoints, euler:64, evaluation seed 0

Post hoc, after Part 3. As the Part 3 grid, except that each fine-tuning epoch trains on a new training set of the run's size (data seed 100 + epoch); the lr-0 fill, the validation loss and the normalisation stay the run's own. "own data" is the Part 3 grid run with the same schedule (the control). Differences are fine-tuned − checkpoint (the Part 1 validation result), per pose, mean ± standard error; the last two columns compare new data with own data. Fine-tune time includes drawing the new data.

### FMPE α=1 3M, fr3_6d, seed 0

| run | data | epochs | start lr | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | val loss before | val loss after | fine-tune time (s) | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict | Δ Err_post, new − own data | Δ median pos., new − own (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| checkpoint | – | – | – | 0.01316 | 7.416e-04 | 2.332 | 6.605 | 0.542 | 1.713 | 0.1054 | 0.9464 | 0.04338 | 0.9855 | 289.9 | 0 | 0 | – | – | – | – | reference | – | – | – | – | – | – |
| fr3_6d_fmpe_e300_s0_ft20e_lr0.0001 | own | 20 | 0.0001 | 0.01316 | 7.355e-04 | 2.325 | 6.587 | 0.5405 | 1.753 | 0.1068 | 0.9459 | 0.04385 | 0.9853 | 304.5 | 0 | 0 | 3.201 | 3.202 | 413.9 | +5.72e-07 ± 0.00015 | no difference | -0.00129 ± 0.014 | no difference | +0.00376 ± 0.0037 | no difference | – | – |
| fr3_6d_fmpe_e300_s0_ft20e_lr0.0001_fresh | new | 20 | 0.0001 | 0.01217 | 7.896e-04 | 2.328 | 6.562 | 0.5435 | 1.76 | 0.1065 | 0.9416 | 0.04884 | 0.9872 | 303.5 | 0 | 0 | 3.201 | 3.192 | 505.2 | -0.000985 ± 0.00021 | better | -0.0179 ± 0.015 | no difference | +0.00423 ± 0.0035 | no difference | -0.000986 ± 0.00023 | -0.0166 ± 0.017 |
| fr3_6d_fmpe_e300_s0_ft20e_lr1e-05 | own | 20 | 1e-05 | 0.01315 | 8.485e-04 | 2.331 | 6.587 | 0.5374 | 1.706 | 0.1067 | 0.9463 | 0.04398 | 0.9856 | 304.6 | 0 | 0 | 3.201 | 3.201 | 413.2 | -6.12e-06 ± 5.7e-05 | no difference | -0.005 ± 0.0085 | no difference | -0.00352 ± 0.0024 | no difference | – | – |
| fr3_6d_fmpe_e300_s0_ft20e_lr1e-05_fresh | new | 20 | 1e-05 | 0.01268 | 7.889e-04 | 2.328 | 6.611 | 0.538 | 1.736 | 0.1072 | 0.9406 | 0.04942 | 0.9868 | 305.1 | 0 | 0 | 3.201 | 3.197 | 507.2 | -0.000477 ± 0.00014 | better | -0.0133 ± 0.0081 | no difference | -0.00185 ± 0.0023 | no difference | -0.000471 ± 0.00014 | -0.00828 ± 0.0094 |

### FMPE α=1 3M, fr3_5d, seed 0

| run | data | epochs | start lr | Err_post | Err_resim | pos. median (mm) | pos. p95 (mm) | rot./axis median (°) | rot./axis p95 (°) | success 1 mm/1° | success 10 mm/5° | joint-limit viol. | coverage | s per 10⁶ samples | redrawn | finite, any joint >10 rad | val loss before | val loss after | fine-tune time (s) | Δ Err_post (paired) | verdict | Δ median pos. (mm) | verdict | Δ median rot./axis (°) | verdict | Δ Err_post, new − own data | Δ median pos., new − own (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| checkpoint | – | – | – | 0.001753 | 1.504e-04 | 1.837 | 5.176 | 0.2727 | 0.8081 | 0.1915 | 0.9644 | 0.03152 | 0.9765 | 296.2 | 0 | 0 | – | – | – | – | reference | – | – | – | – | – | – |
| fr3_5d_fmpe_e300_s0_ft20e_lr0.0001 | own | 20 | 0.0001 | 0.001781 | 1.176e-04 | 1.828 | 5.095 | 0.2727 | 0.8114 | 0.1944 | 0.9643 | 0.03204 | 0.9764 | 304.4 | 0 | 0 | 4.511 | 4.511 | 412.8 | +2.8e-05 ± 2e-05 | no difference | -0.0156 ± 0.01 | no difference | +0.00115 ± 0.0017 | no difference | – | – |
| fr3_5d_fmpe_e300_s0_ft20e_lr0.0001_fresh | new | 20 | 0.0001 | 0.001651 | 1.422e-04 | 1.799 | 5.083 | 0.2696 | 0.8104 | 0.2001 | 0.9619 | 0.03415 | 0.9775 | 304 | 0 | 0 | 4.511 | 4.508 | 505.9 | -0.000102 ± 3.5e-05 | better | -0.0437 ± 0.0098 | better | -0.00371 ± 0.0016 | better | -0.00013 ± 3.1e-05 | -0.0281 ± 0.01 |
| fr3_5d_fmpe_e300_s0_ft20e_lr1e-05 | own | 20 | 1e-05 | 0.001759 | 1.351e-04 | 1.834 | 5.153 | 0.273 | 0.8047 | 0.1918 | 0.9644 | 0.03141 | 0.9764 | 304.2 | 0 | 0 | 4.511 | 4.51 | 411.9 | +5.56e-06 ± 9.1e-06 | no difference | -0.0022 ± 0.005 | no difference | +0.000603 ± 0.00078 | no difference | – | – |
| fr3_5d_fmpe_e300_s0_ft20e_lr1e-05_fresh | new | 20 | 1e-05 | 0.001689 | 1.409e-04 | 1.824 | 5.155 | 0.2717 | 0.8055 | 0.1949 | 0.9617 | 0.03424 | 0.9772 | 303.8 | 0 | 0 | 4.511 | 4.509 | 503.6 | -6.42e-05 ± 2e-05 | better | -0.0137 ± 0.0051 | better | -0.00155 ± 0.00092 | no difference | -6.98e-05 ± 2.1e-05 | -0.0115 ± 0.0052 |

**Rule (written before the runs)**, result written to fr3_task2_part3b_selection.json:

| task | epochs | start lr | Δ Err_post vs checkpoint | Δ median pos. (mm) | passes → test |
|---|---|---|---|---|---|
| fr3_6d | 20 | 0.0001 | -0.000985 ± 0.00021 | -0.0179 ± 0.015 | yes |
| fr3_5d | 20 | 0.0001 | -0.000102 ± 3.5e-05 | -0.0437 ± 0.0098 | yes |
