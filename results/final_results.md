# Tether-SSL — final results

Full-class protocol, 6 datasets, 50 episodes per cell, U ≤ 1000 unlabelled test images, k labelled train shots per class. Every method sees identical episodes. Expert hyper-parameters, the controller and the rule were fitted on ImageNet-1k classes only (no evaluation data). Upper-bound rows use test labels and are NOT methods.

## Average accuracy over all datasets (%)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 79.90 | 79.87 | 79.86 | 79.88 |
| Label Propagation (ZLaP-style) | **81.32** | **83.08** | 84.43 | 86.58 |
| Tip-Adapter | 79.90 | 82.49 | 84.37 | 85.92 |
| LP++ (re-impl.) | 79.90 | 82.06 | 84.47 | **86.98** |
| TransCLIP (re-impl.) | 81.21 | 81.97 | 83.60 | 84.91 |
| Tether-SSL (rule) | 81.21 | 82.01 | 84.67 | 86.93 |
| Tether-SSL (learned) | 81.26 | 82.99 | **84.78** | 85.84 |
| Upper bound: best expert per dataset | 81.62 | 83.46 | 85.59 | 88.11 |
| Upper bound: best expert per episode | 82.13 | 84.09 | 85.93 | 88.37 |

## ImageNet-100 (20 test cl.) (C = 20, U = 1000)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 97.00 ± 0.00 | 97.00 ± 0.00 | 97.00 ± 0.00 | 97.00 ± 0.00 |
| Label Propagation (ZLaP-style) | 97.00 ± 0.00 | 96.95 ± 0.06 | 96.94 ± 0.07 | 96.92 ± 0.08 |
| Tip-Adapter | 97.00 ± 0.00 | 96.89 ± 0.07 | 96.87 ± 0.08 | 96.72 ± 0.11 |
| LP++ (re-impl.) | 97.00 ± 0.00 | 96.69 ± 0.16 | 96.71 ± 0.10 | 96.89 ± 0.10 |
| TransCLIP (re-impl.) | 96.70 ± 0.00 | 96.70 ± 0.02 | 96.72 ± 0.03 | 96.76 ± 0.03 |
| Tether-SSL (rule) | 96.70 ± 0.00 | 96.89 ± 0.04 | 96.93 ± 0.05 | 96.92 ± 0.06 |
| Tether-SSL (learned) | 96.80 ± 0.00 | 96.88 ± 0.06 | 97.00 ± 0.06 | 97.03 ± 0.06 |
| Upper bound: best expert per dataset | 97.00 ± 0.00 | 97.00 ± 0.00 | 97.00 ± 0.00 | 97.00 ± 0.00 |
| Upper bound: best expert per episode | 97.00 ± 0.00 | 97.14 ± 0.04 | 97.14 ± 0.04 | 97.20 ± 0.06 |

## Oxford-Pets (C = 37, U = 1000)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 94.28 ± 0.17 | 94.38 ± 0.18 | 94.39 ± 0.16 | 94.33 ± 0.20 |
| Label Propagation (ZLaP-style) | 94.05 ± 0.17 | 93.36 ± 0.25 | 92.94 ± 0.25 | 92.71 ± 0.24 |
| Tip-Adapter | 94.28 ± 0.17 | 93.29 ± 0.29 | 93.20 ± 0.24 | 92.25 ± 0.30 |
| LP++ (re-impl.) | 94.28 ± 0.17 | 92.80 ± 0.34 | 93.49 ± 0.22 | 93.92 ± 0.22 |
| TransCLIP (re-impl.) | 93.94 ± 0.25 | 93.98 ± 0.24 | 93.93 ± 0.19 | 94.04 ± 0.24 |
| Tether-SSL (rule) | 93.94 ± 0.25 | 94.00 ± 0.24 | 93.69 ± 0.25 | 93.64 ± 0.28 |
| Tether-SSL (learned) | 94.05 ± 0.24 | 94.54 ± 0.22 | 94.55 ± 0.18 | 94.65 ± 0.22 |
| Upper bound: best expert per dataset | 94.28 ± 0.17 | 94.38 ± 0.18 | 94.39 ± 0.16 | 94.33 ± 0.20 |
| Upper bound: best expert per episode | 94.51 ± 0.17 | 94.50 ± 0.19 | 94.52 ± 0.14 | 94.57 ± 0.18 |

## EuroSAT (C = 10, U = 1000)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 46.09 ± 0.49 | 45.88 ± 0.46 | 46.10 ± 0.40 | 45.78 ± 0.47 |
| Label Propagation (ZLaP-style) | 48.84 ± 0.53 | 55.08 ± 0.65 | 60.90 ± 0.99 | 70.61 ± 0.88 |
| Tip-Adapter | 46.09 ± 0.49 | 53.79 ± 1.24 | 61.24 ± 1.20 | 68.27 ± 0.92 |
| LP++ (re-impl.) | 46.09 ± 0.49 | 54.37 ± 1.57 | 63.02 ± 1.28 | 73.01 ± 0.92 |
| TransCLIP (re-impl.) | 49.79 ± 2.03 | 50.40 ± 1.98 | 55.48 ± 1.80 | 57.86 ± 1.35 |
| Tether-SSL (rule) | 49.79 ± 2.03 | 50.40 ± 1.98 | 60.62 ± 1.55 | 69.33 ± 1.56 |
| Tether-SSL (learned) | 49.79 ± 2.02 | 51.37 ± 1.88 | 56.97 ± 1.71 | 59.53 ± 1.26 |
| Upper bound: best expert per dataset | 49.79 ± 2.03 | 55.08 ± 0.65 | 63.02 ± 1.28 | 73.01 ± 0.92 |
| Upper bound: best expert per episode | 52.20 ± 1.31 | 57.86 ± 0.94 | 64.34 ± 1.01 | 73.82 ± 0.68 |

## DTD (C = 47, U = 1000)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 64.53 ± 0.30 | 64.17 ± 0.29 | 64.63 ± 0.24 | 64.48 ± 0.29 |
| Label Propagation (ZLaP-style) | 68.24 ± 0.35 | 68.55 ± 0.35 | 69.60 ± 0.42 | 71.15 ± 0.35 |
| Tip-Adapter | 64.53 ± 0.30 | 67.28 ± 0.36 | 69.57 ± 0.39 | 71.08 ± 0.38 |
| LP++ (re-impl.) | 64.53 ± 0.30 | 68.06 ± 0.45 | 71.50 ± 0.42 | 73.99 ± 0.34 |
| TransCLIP (re-impl.) | 67.12 ± 0.48 | 67.75 ± 0.44 | 69.62 ± 0.43 | 70.91 ± 0.51 |
| Tether-SSL (rule) | 67.12 ± 0.48 | 67.75 ± 0.44 | 69.68 ± 0.48 | 72.49 ± 0.50 |
| Tether-SSL (learned) | 67.15 ± 0.48 | 69.62 ± 0.41 | 72.16 ± 0.38 | 73.25 ± 0.47 |
| Upper bound: best expert per dataset | 68.24 ± 0.35 | 68.55 ± 0.35 | 71.50 ± 0.42 | 73.99 ± 0.34 |
| Upper bound: best expert per episode | 68.43 ± 0.34 | 69.24 ± 0.35 | 71.67 ± 0.37 | 74.08 ± 0.31 |

## Flowers-102 (C = 102, U = 1000)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 85.81 ± 0.28 | 85.96 ± 0.26 | 85.53 ± 0.27 | 85.95 ± 0.26 |
| Label Propagation (ZLaP-style) | 87.97 ± 0.28 | 93.91 ± 0.28 | 96.11 ± 0.24 | 97.85 ± 0.14 |
| Tip-Adapter | 85.81 ± 0.28 | 92.39 ± 0.23 | 94.65 ± 0.23 | 96.69 ± 0.18 |
| LP++ (re-impl.) | 85.81 ± 0.28 | 91.14 ± 0.29 | 92.17 ± 0.26 | 93.03 ± 0.23 |
| TransCLIP (re-impl.) | 88.63 ± 0.35 | 91.79 ± 0.38 | 94.84 ± 0.43 | 98.60 ± 0.17 |
| Tether-SSL (rule) | 88.63 ± 0.35 | 91.79 ± 0.38 | 95.94 ± 0.24 | 97.97 ± 0.16 |
| Tether-SSL (learned) | 88.64 ± 0.36 | 93.74 ± 0.29 | 96.29 ± 0.27 | 98.47 ± 0.12 |
| Upper bound: best expert per dataset | 88.63 ± 0.35 | 93.91 ± 0.28 | 96.11 ± 0.24 | 98.60 ± 0.17 |
| Upper bound: best expert per episode | 88.74 ± 0.32 | 93.91 ± 0.28 | 96.25 ± 0.24 | 98.67 ± 0.13 |

## Food-101 (C = 101, U = 1000)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 91.68 ± 0.24 | 91.83 ± 0.29 | 91.54 ± 0.23 | 91.72 ± 0.23 |
| Label Propagation (ZLaP-style) | 91.79 ± 0.23 | 90.61 ± 0.26 | 90.07 ± 0.26 | 90.25 ± 0.22 |
| Tip-Adapter | 91.68 ± 0.24 | 91.29 ± 0.28 | 90.69 ± 0.26 | 90.51 ± 0.23 |
| LP++ (re-impl.) | 91.68 ± 0.24 | 89.31 ± 0.32 | 89.91 ± 0.23 | 91.02 ± 0.29 |
| TransCLIP (re-impl.) | 91.08 ± 0.25 | 91.20 ± 0.26 | 91.02 ± 0.25 | 91.26 ± 0.27 |
| Tether-SSL (rule) | 91.08 ± 0.25 | 91.23 ± 0.26 | 91.14 ± 0.26 | 91.23 ± 0.32 |
| Tether-SSL (learned) | 91.14 ± 0.24 | 91.78 ± 0.25 | 91.70 ± 0.23 | 92.11 ± 0.25 |
| Upper bound: best expert per dataset | 91.79 ± 0.23 | 91.83 ± 0.29 | 91.54 ± 0.23 | 91.72 ± 0.23 |
| Upper bound: best expert per episode | 91.92 ± 0.23 | 91.90 ± 0.29 | 91.64 ± 0.22 | 91.87 ± 0.22 |

## Mean controller weights (Tether-SSL, learned)

| Dataset | k | zs | lp | tip | lpp | tc |
|---|---|---|---|---|---|---|
| ImageNet-100 (20 test cl.) | 0 | 0.00 | 0.03 | 0.00 | 0.39 | 0.57 |
| ImageNet-100 (20 test cl.) | 1 | 0.00 | 0.05 | 0.00 | 0.60 | 0.35 |
| ImageNet-100 (20 test cl.) | 2 | 0.00 | 0.04 | 0.00 | 0.61 | 0.35 |
| ImageNet-100 (20 test cl.) | 4 | 0.00 | 0.03 | 0.00 | 0.61 | 0.36 |
| Oxford-Pets | 0 | 0.00 | 0.03 | 0.00 | 0.42 | 0.55 |
| Oxford-Pets | 1 | 0.00 | 0.05 | 0.00 | 0.66 | 0.29 |
| Oxford-Pets | 2 | 0.00 | 0.05 | 0.00 | 0.67 | 0.28 |
| Oxford-Pets | 4 | 0.00 | 0.04 | 0.00 | 0.67 | 0.29 |
| EuroSAT | 0 | 0.00 | 0.01 | 0.00 | 0.05 | 0.94 |
| EuroSAT | 1 | 0.00 | 0.07 | 0.00 | 0.25 | 0.67 |
| EuroSAT | 2 | 0.00 | 0.07 | 0.00 | 0.27 | 0.65 |
| EuroSAT | 4 | 0.00 | 0.06 | 0.00 | 0.26 | 0.68 |
| DTD | 0 | 0.00 | 0.02 | 0.00 | 0.21 | 0.76 |
| DTD | 1 | 0.00 | 0.07 | 0.00 | 0.56 | 0.37 |
| DTD | 2 | 0.00 | 0.07 | 0.00 | 0.58 | 0.35 |
| DTD | 4 | 0.00 | 0.06 | 0.00 | 0.57 | 0.37 |
| Flowers-102 | 0 | 0.00 | 0.03 | 0.00 | 0.47 | 0.49 |
| Flowers-102 | 1 | 0.00 | 0.06 | 0.00 | 0.73 | 0.21 |
| Flowers-102 | 2 | 0.00 | 0.05 | 0.00 | 0.73 | 0.22 |
| Flowers-102 | 4 | 0.00 | 0.04 | 0.00 | 0.71 | 0.25 |
| Food-101 | 0 | 0.00 | 0.03 | 0.00 | 0.54 | 0.43 |
| Food-101 | 1 | 0.00 | 0.05 | 0.00 | 0.78 | 0.17 |
| Food-101 | 2 | 0.00 | 0.04 | 0.00 | 0.79 | 0.16 |
| Food-101 | 4 | 0.00 | 0.03 | 0.00 | 0.79 | 0.17 |

## Setup

- rule (tuned on ImageNet-1k validation): `{'k0_expert': 'tc', 'k1_threshold': 0.95, 'k1_expert': 'tc'}`
- expert hyper-parameters: `{'lp': {'k_img': 5, 'lam': 1.0, 'alpha': 0.8}, 'tip': {'alpha': 10.0, 'beta': 5.5}, 'lpp': {'steps': 1000}, 'tc': {'tau': 0.1, 'lam_kl': 1.0}}`
- validation mean accuracy (ImageNet-1k held-out classes): zs=82.73, lp=91.70, tip=87.15, lpp=88.82, tc=92.68, learned=93.17, rule=92.53, oracle_episode=93.08
