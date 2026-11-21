# T63 scoped grid: summary

jobs scored 85 of 88; failed 3
- failed: PPL H0 k=60 N=300 rep=2: FunctionTimeoutError: Task's current input in-01M7Z84WYQDX3X8BWG46Q372MY:1795271324649-0 hit its timeout of 600s
- failed: HB-SCX HLC k=100 N=1000 rep=0: FunctionTimeoutError: Task's current input in-01M7Z84TME7X9WT995R9AH49Q3:1795271322274-0 hit its timeout of 1000s
- failed: PPL HLC k=60 N=300 rep=1: FunctionTimeoutError: Task's current input in-01M7Z84XDWD3K1PGDZTMSZQJMW:1795271325135-0 hit its timeout of 600s

## k = 100, N = 1000

Mean regret % (material flips / decisions)

| truth | PPL | HB-SCX | HB-SCX-sel | HB-IL |
|---|---|---|---|---|
| H3 | 0.80 (9/30) | 2.23 (16/30) | 2.77 (18/30) | 4.03 (18/30) |
| H0 | 0.20 (2/18) | 0.47 (9/18) | 0.40 (4/18) | 0.14 (3/18) |
| HLC | 0.24 (3/18) | 0.25 (3/12) | 0.18 (3/18) | 17.50 (12/18) |

Main (H3): incumbent - PPL regret, pts (> 0: PPL better)

| decision | incumbent | gap | 95% CI | p | Holm p | flips >0.5 PPL / inc | call |
|---|---|---|---|---|---|---|---|
| bundle2 | HB-SCX | +4.97 | [+0.14, +9.80] | 0.046 | 0.276 | 1 / 4 | inconclusive |
| bundle3 | HB-SCX | +2.08 | [-5.79, +9.95] | 0.503 | 1 | 4 / 4 | inconclusive |
| turf4 | HB-SCX-sel | +0.15 | [-0.29, +0.58] | 0.403 | 1 | 1 / 1 | inconclusive |
| addon | HB-SCX | +1.45 | [-0.33, +3.24] | 0.0865 | 0.432 | 1 / 4 | inconclusive |
| retarget | HB-SCX | -0.09 | [-0.73, +0.54] | 0.701 | 1 | 2 / 2 | TIE |
| turf4_period | HB-SCX | +0.00 | [-0.06, +0.07] | 0.896 | 1 | 0 / 0 | TIE |

- Guard H0: flips PPL 7 vs HB-IL 7 on 3 matched datasets (limit +24)
- Guard HLC: flips PPL 5 vs HB-SCX 6 on 2 matched datasets (limit +24)

In-sample - holdout log-likelihood per menu (each arm on its own scale: HB arms exact menu likelihood, PPL item margins)

| truth | PPL | HB-SCX | HB-SCX-sel | HB-IL |
|---|---|---|---|---|
| H3 | +0.067 | +7.803 | +7.207 | +6.712 |
| H0 | +0.062 | +7.675 | +6.657 | +6.264 |
| HLC | +0.028 | +7.925 | +7.064 | +7.170 |

|dP| pts, H3

| metric | PPL | HB-SCX | HB-SCX-sel | HB-IL |
|---|---|---|---|---|
| joint2_mae_pts | 0.255 | 0.292 | 0.303 | 0.281 |
| xjoint_mae_pts | 0.231 | 0.368 | 0.316 | 0.246 |

## k = 60, N = 300

Mean regret % (material flips / decisions)

| truth | PPL | HB-SCX | HB-SCX-sel | HB-IL |
|---|---|---|---|---|
| H3 | 2.38 (14/30) | 2.92 (16/30) | 3.17 (18/30) | 3.96 (18/30) |
| H0 | 1.30 (4/12) | 1.27 (6/18) | 0.96 (7/18) | 1.08 (8/18) |
| HLC | 0.43 (2/12) | 0.33 (3/18) | 0.34 (3/18) | 13.19 (11/18) |

Main (H3): incumbent - PPL regret, pts (> 0: PPL better)

| decision | incumbent | gap | 95% CI | p | Holm p | flips >0.5 PPL / inc | call |
|---|---|---|---|---|---|---|---|
| bundle2 | HB-SCX | -0.49 | [-6.49, +5.51] | 0.831 | 1 | 4 / 3 | inconclusive |
| bundle3 | HB-SCX | +0.40 | [-10.97, +11.77] | 0.927 | 1 | 3 / 4 | inconclusive |
| turf4 | HB-SCX-sel | -0.01 | [-0.33, +0.31] | 0.927 | 1 | 2 / 3 | TIE |
| addon | HB-SCX-sel | +0.60 | [-5.50, +6.70] | 0.799 | 1 | 3 / 4 | inconclusive |
| retarget | HB-SCX-sel | +0.57 | [-5.44, +6.57] | 0.807 | 1 | 2 / 2 | inconclusive |
| turf4_period | HB-SCX-sel | +0.02 | [-0.06, +0.09] | 0.606 | 1 | 0 / 0 | TIE |

- Guard H0: flips PPL 11 vs HB-IL 11 on 2 matched datasets (limit +24)
- Guard HLC: flips PPL 6 vs HB-SCX 6 on 2 matched datasets (limit +24)

In-sample - holdout log-likelihood per menu (each arm on its own scale: HB arms exact menu likelihood, PPL item margins)

| truth | PPL | HB-SCX | HB-SCX-sel | HB-IL |
|---|---|---|---|---|
| H3 | +0.056 | +5.719 | +4.854 | +4.307 |
| H0 | +0.237 | +6.111 | +4.869 | +4.389 |
| HLC | +0.095 | +5.797 | +4.718 | +4.475 |

|dP| pts, H3

| metric | PPL | HB-SCX | HB-SCX-sel | HB-IL |
|---|---|---|---|---|
| joint2_mae_pts | 0.441 | 0.473 | 0.448 | 0.415 |
| xjoint_mae_pts | 0.395 | 0.482 | 0.404 | 0.381 |