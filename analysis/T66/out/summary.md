# T66 comparison: Gibbs vs PPL on T63's H3 datasets


## k = 100, N = 1000 (5 datasets)

| decision | PPL - Gibbs regret | 95% CI | p | Holm p | material flips PPL / Gibbs | call |
|---|---|---|---|---|---|---|
| bundle2 | +0.17 | [-0.30, +0.64] | 0.374 | 1 | 1 / 1 | inconclusive |
| bundle3 | +0.39 | [-2.36, +3.15] | 0.714 | 1 | 4 / 3 | inconclusive |
| turf4 | +0.09 | [-0.21, +0.40] | 0.449 | 1 | 1 / 0 | TIE |
| addon | -0.05 | [-0.39, +0.28] | 0.68 | 1 | 1 / 2 | TIE |
| retarget | +0.42 | [-2.84, +3.69] | 0.737 | 1 | 2 / 2 | inconclusive |
| turf4_period | +0.03 | [-0.07, +0.12] | 0.483 | 1 | 0 / 0 | TIE |

Mean regret over decisions: Gibbs 0.63, PPL 0.80; PPL - Gibbs +0.17 [-0.41, +0.76], p 0.455

| |dP| pts | Gibbs | PPL | PPL - Gibbs | 95% CI | p |
|---|---|---|---|---|---|
| marg_mae_pts | 0.484 | 0.503 | +0.020 | [-0.041, +0.080] | 0.417 |
| joint2_mae_pts | 0.246 | 0.255 | +0.009 | [+0.000, +0.019] | 0.0491 |
| joint3_mae_pts | 0.110 | 0.114 | +0.004 | [+0.002, +0.006] | 0.00886 |
| xjoint_mae_pts | 0.222 | 0.231 | +0.009 | [-0.002, +0.021] | 0.0866 |

Gibbs: buy-rate bias -0.07 pts; Om diagonal 0.327, 0.319, 0.313, 0.324, 0.328 (truth 0.40); taste share 0.946 (truth 0.942); fit seconds 1404

## k = 60, N = 300 (5 datasets)

| decision | PPL - Gibbs regret | 95% CI | p | Holm p | material flips PPL / Gibbs | call |
|---|---|---|---|---|---|---|
| bundle2 | +3.68 | [-2.44, +9.81] | 0.17 | 1 | 4 / 2 | inconclusive |
| bundle3 | +1.47 | [-2.38, +5.32] | 0.349 | 1 | 3 / 3 | inconclusive |
| turf4 | -0.03 | [-0.32, +0.25] | 0.752 | 1 | 2 / 3 | TIE |
| addon | +0.00 | [-0.44, +0.44] | 1 | 1 | 3 / 3 | TIE |
| retarget | -0.55 | [-6.37, +5.26] | 0.805 | 1 | 2 / 2 | inconclusive |
| turf4_period | -0.01 | [-0.04, +0.02] | 0.582 | 1 | 0 / 0 | TIE |

Mean regret over decisions: Gibbs 1.62, PPL 2.38; PPL - Gibbs +0.76 [-1.22, +2.74], p 0.347

| |dP| pts | Gibbs | PPL | PPL - Gibbs | 95% CI | p |
|---|---|---|---|---|---|
| marg_mae_pts | 0.951 | 0.940 | -0.011 | [-0.053, +0.032] | 0.528 |
| joint2_mae_pts | 0.423 | 0.441 | +0.018 | [+0.009, +0.027] | 0.00514 |
| joint3_mae_pts | 0.169 | 0.181 | +0.012 | [+0.005, +0.019] | 0.00738 |
| xjoint_mae_pts | 0.381 | 0.395 | +0.014 | [+0.005, +0.024] | 0.0135 |

Gibbs: buy-rate bias +0.36 pts; Om diagonal 0.312, 0.321, 0.315, 0.320, 0.314 (truth 0.40); taste share 0.925 (truth 0.921); fit seconds 367