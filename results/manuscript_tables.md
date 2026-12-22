### Table 1. Prediction error on the two evaluation sets

| Model | Set | B0 MSE | B MSE | T1 MSE | Shifted MSE | Gain | Reduction (%) | Keys improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bingham | V1 | 218.1910 | 14.8415 | 12.4885 | 14.8550 | 2.3529 | 15.85 | 118/192 |
| Bingham | V2 | 206.2228 | 11.8103 | 9.9994 | 11.7945 | 1.8109 | 15.33 | 124/192 |
| ACG | V1 | 218.1910 | 14.8355 | 12.4882 | 14.8486 | 2.3474 | 15.82 | 118/192 |
| ACG | V2 | 206.2228 | 11.8029 | 9.9977 | 11.7878 | 1.8052 | 15.29 | 124/192 |

### Table 2. Paired contrasts for scale, pooling and the photographer penalty

| Comparison | Contrast | Bingham V1 | Bingham V2 | ACG V1 | ACG V2 | E | C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Binary reference | B-T1 | 2.3529 | 1.8109 | 2.3474 | 1.8052 | 4 | 4 |
| Binary reference | B-S1 | 2.0824 | 1.6351 | 2.0772 | 1.6296 | 4 | 4 |
| Binary reference | B-T0 | 3.2857 | 2.2520 | 3.2797 | 2.2447 | 4 | 4 |
| Binary reference | B-S0 | 2.8355 | 2.0145 | 2.8295 | 2.0071 | 4 | 4 |
| Tail estimate | S1-T1 | 0.2705 | 0.1758 | 0.2701 | 0.1756 | 4 | 4 |
| Tail estimate | S0-T0 | 0.4502 | 0.2375 | 0.4502 | 0.2375 | 4 | 2 |
| Regularization | T0-T1 | -0.9327 | -0.4411 | -0.9323 | -0.4395 | 2 | 0 |
| Regularization | Tiso-T1 | -0.4891 | -0.2659 | -0.4892 | -0.2650 | 4 | 2 |
| Regularization | S0-S1 | -0.7531 | -0.3794 | -0.7523 | -0.3775 | 2 | 0 |
| Regularization | M0-M1 | -1.0934 | -0.9363 | -1.0891 | -0.9317 | 4 | 2 |
| Other controls | M1-T1 | 1.3335 | 1.0000 | 1.3321 | 0.9982 | 4 | 4 |
| Other controls | M0-T0 | 1.1728 | 0.5048 | 1.1754 | 0.5060 | 0 | 0 |
| Other controls | Tshift-T1 | 2.3665 | 1.7951 | 2.3605 | 1.7901 | 4 | 4 |

### Table 3A. Prediction error within the top-20 set

| Model | Set | B MSE | T1 MSE | Reduction (%) | B RMSE | T1 RMSE | Gain share (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bingham | V1 | 83.073 | 65.231 | 21.48 | 9.11 | 8.08 | 78.99 |
| Bingham | V2 | 50.163 | 38.689 | 22.87 | 7.08 | 6.22 | 66.00 |
| ACG | V1 | 83.040 | 65.231 | 21.45 | 9.11 | 8.08 | 79.03 |
| ACG | V2 | 50.128 | 38.680 | 22.84 | 7.08 | 6.22 | 66.06 |

### Table 3B. Missed exceedances across all eligible keys

| Model | Set | Eligible pairs | B missed pairs | T1 missed pairs | B keys missed | T1 keys missed |
| --- | --- | --- | --- | --- | --- | --- |
| Bingham | V1 | 1472 | 239 | 256 | 8/46 | 8/46 |
| Bingham | V2 | 1696 | 364 | 320 | 12/53 | 10/53 |
| ACG | V1 | 1472 | 239 | 254 | 8/46 | 8/46 |
| ACG | V2 | 1696 | 364 | 320 | 12/53 | 10/53 |

### Table 3C. Misses and prediction errors for selected Bingham keys

| Set | Key index | Events per 30,000 | B misses | T1 misses | B RMSE | T1 RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| V1 | 168 | 33 | 15 | 32 | 0.996 | 1.002 |
| V2 | 9 | 32 | 12 | 0 | 0.664 | 0.085 |
| V2 | 21 | 40 | 32 | 0 | 4.363 | 2.854 |
| V1 | 152 | 467 | 0 | 0 | 3.682 | 3.558 |
| V2 | 152 | 449 | 0 | 0 | 2.318 | 2.442 |

### Table 4. Top-20 inspection with and without the photographer penalty

| Rule | MSE gain (%) | Same set | Reordered | Changed positions | V1 excess | V2 excess |
| --- | --- | --- | --- | --- | --- | --- |
| B | — | — | — | — | 1713 | 1688 |
| T1 | 15.29–15.85 | 64 | 64 | 11–14 | 1713 | 1688 |
| S1 | 13.81–14.03 | 64 | 64 | 10–14 | 1713 | 1688 |
| S0 | 17.01–19.11 | 0 | 64 | 14–16 | 1741 | 1724 |
| T0 | 19.02–22.14 | 0 | 64 | 15–16 | 1741 | 1724 |

### Table 5. Detections found and count forecast error by inspection budget

| Keys | Same set | V1 count difference | V2 count difference | V1 B RMSE | V1 T1 RMSE | V2 B RMSE | V2 T1 RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0/64 | +14.00 | -11.00 | 20.50 | 21.88 | 15.50 | 16.88 |
| 10 | 0/64 | +23.38 | +19.00 | 25.34 | 22.41 | 28.78 | 25.77 |
| 20 | 64/64 | 0.00 | 0.00 | 37.92 | 47.94 | 62.92 | 72.94 |
| 25 | 0/64 | +12.00 | +20.00 | 88.85 | 111.42 | 125.85 | 148.42 |
| 30 | 28/64 | -4.50 | -8.66 | 78.79 | 114.44 | 95.07 | 130.60 |
