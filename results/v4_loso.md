# v4 controller: leave-one-source-out results (SOURCE datasets only)

Every row is scored on a source the method did not see during fitting (prior, controller and all baselines refitted per fold). No DEV or FROZEN-TEST data is used here.

- Chosen setting: m = 20.0, z_gate = None, w_cap = 1.0, h_min = 0.0, delta = None; final beta = 0.65.
- Mean held-out accuracy of the chosen setting: 77.66%.
- Fit time: 14.9 min.

| Method | cifar100 | gtsrb | imagenet1k | omniglot | mean | worst |
|---|---|---|---|---|---|---|
| zs | 70.41 | 49.80 | 81.91 | 14.94 | 54.26 | 14.94 |
| lp | 76.83 | 62.71 | 89.52 | 72.96 | 75.50 | 62.71 |
| tip | 74.73 | 58.19 | 85.90 | 66.55 | 71.34 | 58.19 |
| lpp | 78.95 | 63.75 | 90.25 | 59.43 | 73.10 | 59.43 |
| tc | 73.77 | 58.17 | 86.45 | 71.40 | 72.45 | 58.17 |
| uniform | 76.81 | 63.08 | 88.55 | 73.48 | 75.48 | 63.08 |
| cv_argmax | 78.01 | 63.43 | 90.09 | 69.74 | 75.32 | 63.43 |
| best_single_src | 76.83 | 62.71 | 89.52 | 59.43 | 72.12 | 59.43 |
| fixed_weights_src | 78.24 | 66.05 | 90.91 | 72.95 | 77.04 | 66.05 |
| v4 | 80.04 | 66.14 | 90.83 | 73.64 | 77.66 | 66.14 |
| v4_no_gate | 80.04 | 66.14 | 90.83 | 73.64 | 77.66 | 66.14 |
| v4_no_fallback | 80.04 | 66.14 | 90.83 | 73.64 | 77.66 | 66.14 |
| v4_soft_only | 80.04 | 66.14 | 90.83 | 73.64 | 77.66 | 66.14 |
| v4_evidence_only | 78.91 | 65.48 | 90.27 | 74.29 | 77.24 | 65.48 |

## Grid (mean held-out accuracy, top 10)

| m | z_gate | w_cap | h_min | delta | mean |
|---|---|---|---|---|---|
| 20.0 | None | 1.0 | 0.0 | None | 77.66 |
| 20.0 | -0.5 | 0.2 | 0.0 | None | 77.66 |
| 20.0 | -0.5 | 0.2 | 0.5 | None | 77.66 |
| 20.0 | 0.0 | 0.2 | 0.0 | None | 77.66 |
| 20.0 | 0.0 | 0.2 | 0.5 | None | 77.66 |
| 20.0 | 1.0 | 0.2 | 0.0 | None | 77.66 |
| 20.0 | 1.0 | 0.2 | 0.5 | None | 77.66 |
| 20.0 | 2.0 | 0.2 | 0.0 | None | 77.66 |
| 20.0 | 2.0 | 0.2 | 0.5 | None | 77.66 |
| 80.0 | None | 1.0 | 0.0 | None | 77.65 |
