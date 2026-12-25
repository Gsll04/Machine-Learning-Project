# Feature Selection Ablation Summary

- Dataset features evaluated: `107`
- Comparable selector runs counted: `34` (`K_VALUES=[20, 50]`, probe: `RFC n_estimators=200`)
- Leakage guard: imputer, `StandardScaler`, `MinMaxScaler(clip=True)` (for `Chi2`), and all selectors fitted strictly on training partitions.
- Boruta was executed on training data only.

## Best Results per Experiment (Macro-F1)

| Experiment | Method | k | Accuracy | Macro-F1 | Weighted-F1 |
| --- | --- | :---: | :---: | :---: | :---: |
| Mixed_User | `MI` | 50 | 0.8933 | 0.8938 | 0.8937 |
| Mixed_User | `Boruta` | 94 | 0.8933 | 0.8938 | 0.8935 |
| Mixed_User | `RFE_DTC` | 50 | 0.8900 | 0.8903 | 0.8899 |
| Mixed_User | `RFE_RFC` | 50 | 0.8867 | 0.8877 | 0.8870 |
| Mixed_User | `Lasso_L1_OVR` | 50 | 0.8867 | 0.8872 | 0.8870 |
| Unseen_User | `RFE_DTC` | 20 | 0.8784 | 0.8782 | 0.8782 |
| Unseen_User | `RFE_DTC` | 50 | 0.8784 | 0.8779 | 0.8779 |
| Unseen_User | `RFE_SVC_linear` | 50 | 0.8757 | 0.8756 | 0.8756 |
| Unseen_User | `ANOVA` | 20 | 0.8730 | 0.8727 | 0.8727 |
| Unseen_User | `RFE_RFC` | 20 | 0.8703 | 0.8700 | 0.8700 |

## Top 20 Most Consistently Selected Features

1. `burst_1_dur_ratio` — selected in **34/34** runs (100.0%)
2. `burst_2_dur_ratio` — selected in **34/34** runs (100.0%)
3. `burst_3_dur_ratio` — selected in **34/34** runs (100.0%)
4. `burst_dur_diff_first_last` — selected in **34/34** runs (100.0%)
5. `active_span_ratio` — selected in **33/34** runs (97.1%)
6. `longest_pause_sec` — selected in **32/34** runs (94.1%)
7. `burst_count` — selected in **30/34** runs (88.2%)
8. `burst_dur_cv` — selected in **30/34** runs (88.2%)
9. `burst_mean_dur_sec` — selected in **30/34** runs (88.2%)
10. `mfcc_delta_1_std` — selected in **29/34** runs (85.3%)
11. `span_energy_t3` — selected in **29/34** runs (85.3%)
12. `active_duration_sec` — selected in **28/34** runs (82.3%)
13. `span_duration_sec` — selected in **28/34** runs (82.3%)
14. `span_energy_t1` — selected in **28/34** runs (82.3%)
15. `f0_rel_t3_st` — selected in **27/34** runs (79.4%)
16. `f0_within_burst_slope_hz_s` — selected in **26/34** runs (76.5%)
17. `f0_within_burst_slope_st_s` — selected in **26/34** runs (76.5%)
18. `span_energy_t2` — selected in **26/34** runs (76.5%)
19. `energy_center_pos` — selected in **24/34** runs (70.6%)
20. `f0_rel_t1_st` — selected in **23/34** runs (67.7%)