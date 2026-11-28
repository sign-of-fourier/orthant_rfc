## Mean regret % by truth (material flips / decisions)

| truth | IL | SCX | IFM | HB-IL | HB-SCX | PMVP |
|---|---|---|---|---|---|---|
| H0 | 0.24 (14/180) | 0.73 (33/180) | 0.77 (37/180) | 0.46 (24/180) | 0.79 (38/180) | 0.81 (38/180) |
| H1 | 3.58 (81/180) | 1.72 (50/180) | 1.58 (43/180) | 1.24 (32/180) | 1.09 (44/180) | 1.90 (53/180) |
| H2 | 9.89 (98/180) | 0.42 (24/180) | 0.43 (25/180) | 8.52 (95/180) | 1.40 (40/180) | 0.44 (30/180) |
| H3 | 5.50 (110/180) | 0.76 (29/180) | 0.84 (33/180) | 4.03 (89/180) | 0.96 (48/180) | 0.84 (37/180) |
| HLC | 13.02 (105/180) | 0.15 (13/180) | 0.15 (12/180) | 9.09 (86/180) | 0.25 (18/180) | 0.18 (18/180) |

## Pool H1-H3: mean regret % by decision

| decision | IL | SCX | IFM | HB-IL | HB-SCX | PMVP |
|---|---|---|---|---|---|---|
| bundle2 | 12.02 | 1.01 | 0.89 | 8.08 | 1.71 | 1.34 |
| bundle3 | 13.08 | 1.61 | 1.53 | 11.79 | 2.80 | 2.49 |
| turf4 | 1.44 | 0.18 | 0.19 | 1.07 | 0.27 | 0.15 |
| addon | 8.50 | 0.24 | 0.23 | 5.60 | 0.96 | 1.00 |
| retarget | 2.74 | 2.72 | 2.80 | 0.95 | 1.10 | 1.36 |
| turf4_period | 0.20 | 0.05 | 0.06 | 0.08 | 0.07 | 0.04 |

## Main call (pool H1-H3, all k and N, all decisions): incumbent − PMVP regret, pts

Better incumbent per decision: {'bundle2': 'HB-SCX', 'bundle3': 'HB-SCX', 'turf4': 'HB-SCX', 'addon': 'HB-SCX', 'retarget': 'HB-IL', 'turf4_period': 'HB-SCX'}

- Pooled: +0.06 [-0.34, +0.47], p 0.753 (paired over 90 datasets)
- Material flips: PMVP 120, incumbent 132 of 540

| decision | incumbent | incumbent − PMVP | 95% CI | p | Holm p |
|---|---|---|---|---|---|
| bundle2 | HB-SCX | +0.37 | [-0.38, +1.12] | 0.33 | 0.991 |
| bundle3 | HB-SCX | +0.31 | [-1.37, +2.00] | 0.713 | 1 |
| turf4 | HB-SCX | +0.12 | [+0.01, +0.23] | 0.0302 | 0.181 |
| addon | HB-SCX | -0.04 | [-0.93, +0.85] | 0.932 | 1 |
| retarget | HB-IL | -0.40 | [-0.79, -0.01] | 0.0441 | 0.22 |
| turf4_period | HB-SCX | +0.03 | [-0.00, +0.05] | 0.0537 | 0.22 |

## Main gap by k and N (incumbent − PMVP, pts)

| k | N | gap | 95% CI | p |
|---|---|---|---|---|
| 8 | 300 | -0.76 | [-2.09, +0.58] | 0.244 |
| 8 | 1000 | +0.23 | [+0.01, +0.45] | 0.0431 |
| 12 | 300 | +0.35 | [-1.05, +1.74] | 0.603 |
| 12 | 1000 | +0.73 | [+0.21, +1.24] | 0.00895 |
| 30 | 300 | +0.39 | [-1.02, +1.80] | 0.563 |
| 30 | 1000 | -0.55 | [-1.46, +0.36] | 0.218 |

- PMVP vs IFM (pool H1-H3, all decisions): IFM − PMVP -0.11 [-0.47, +0.25], p 0.541
- PMVP vs IFM, next-visit + period decisions: +0.73 [+0.21, +1.24], p 0.00637
- Guard H0: flips PMVP 64 vs IL 39 (limit +24)
- Guard HLC: flips PMVP 33 vs HB-SCX 28 (limit +24)

## Recovery (PMVP)

| truth | k | taste share est (mean) | truth | mean abs err | coverage (H3, k <= 12) |
|---|---|---|---|---|---|
| H0 | 8 | -0.036 | nan | nan | |
| H0 | 12 | -0.040 | nan | nan | |
| H0 | 30 | 0.217 | nan | nan | |
| H1 | 8 | 1.007 | 1.000 | 0.026 | |
| H1 | 12 | 0.998 | 1.000 | 0.019 | |
| H1 | 30 | 1.002 | 1.000 | 0.014 | |
| H2 | 8 | -0.017 | 0.000 | 0.048 | |
| H2 | 12 | -0.049 | 0.000 | 0.055 | |
| H2 | 30 | -0.026 | 0.000 | 0.026 | |
| H3 | 8 | 0.728 | 0.724 | 0.029 | 0.963 |
| H3 | 12 | 0.659 | 0.687 | 0.028 | 0.930 |
| H3 | 30 | 0.721 | 0.833 | 0.112 | |

## Probability error, |dP| in pts (pool H1-H3)

| metric | IL | SCX | IFM | HB-IL | HB-SCX | PMVP |
|---|---|---|---|---|---|---|
| joint2_mae_pts | 1.266 | 0.429 | 0.421 | 0.679 | 0.680 | 0.614 |
| xjoint_mae_pts | 1.152 | 1.218 | 1.134 | 0.413 | 0.417 | 0.596 |