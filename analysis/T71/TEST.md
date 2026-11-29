# T71 (stylized): product-line positioning under a joint "every product stays listed" chance constraint (2026-11-28)

Requested by the user as a stylized engine showcase. Not committed. Script `t71.py`, results `out/summary.md`,
`out/results.csv` (`out/results_infeasible_d32.csv`: first d = 32 attempt, hurdle unreachable, void).

## Design
A brand places d products (SKUs) on a 2-D preference map. Mean contribution from segment ideal points with
cannibalization between nearby products; demand shocks N(0, Sigma(x)) with correlation rising as products get
closer (max 0.8). Maximize total expected contribution s.t. P(every product clears the retailer hurdle) >= 0.90:
one d-dim orthant whose covariance moves with the design. SLSQP, forward-difference constraint gradient (2d + 1
orthants per step, batched), max 200 iterations, same start per arm, 3 starts per d (d = 16, 32, 48). Final design
scored by GHK 2^15 (8 scramblings). Arms: engine low / high / highest / smooth / ovus; GHK-256 and GHK-1024 with fixed
Sobol points and fixed variable order (smooth, deterministic: the QMC incumbent); engine high with a Plackett
gradient (derivative first, conditional orthants by the engine: 1 + d + d(d-1)/2 rows per gradient); plain MC
10,000 with fixed draws (indicator). multivariate-probit 0.3.6, 2 threads, local.

Hurdles set per d so a P >= 0.9 design exists. d = 48 was rerun at a tighter hurdle (-0.7) so the constraint binds
(first two d = 48 attempts: not binding, speed only).

## Result: engine wins against GHK and MC, modestly against OVUS (3 starts per d: indicative, no CIs)
Optimizer wall time (median), all arms reaching the same layout unless noted:

| d | engine | OVUS | GHK-256 | GHK-1024 |
|---|---|---|---|---|
| 16 (binding) | highest 1.5 s, gap 0.014, 3/3 feasible | 3.2 s, no convergence, 0/3 feasible | 1.7 s, gap 0.14, 2/3 | 7.3 s, gap 0.13, 3/3 |
| 32 (binding on some starts) | high 2.5 s, low 1.9 s | 4.4 s, gap 0.10 | 6.9 s | 21.6 s |
| 48 (binding, rerun) | high 8.9 s, P 0.914-0.937 (conservative, gap 0.09 = 0.2%); highest 21.5 s, P 0.904 | 28.4 s, cap hit 2/3 | 22.4 s, P 0.898 | 64.3 s, P 0.899 |

- vs GHK-1024: 3-8x faster for the same answer; vs GHK-256: 1.1x at d = 16 (but worse layouts), 2.4-2.8x at d = 32-48.
- vs OVUS: OVUS fails to converge at d = 16 and lands on a worse layout on one d = 32 start; at d = 48 it is within 1.1x.
- engine high and low do not converge at d = 16 (200 iterations); highest and smooth do. Not diagnosed.
- Plackett gradient: correct (matches GHK central differences to 1.4e-4) but 5-12x the time of finite differences;
  the design moves every pair of Sigma, so it needs d(d-1)/2 conditionals.
- MC with an indicator: infeasible at d = 16-32 (P_ref 0.59-0.90), 45-140 s.
- Wall time includes SLSQP and model overhead, which dilutes the per-orthant speed gap (low vs high differ ~5-10x per
  call, 1.2-1.3x here).

## Next
Tighten the d = 48 hurdle so it binds; reframe the uncertainty as conjoint estimation uncertainty (G V G' + per-SKU
noise; user approved); proposed E: 100K-item GP slate, q = 32, joint/swap search (user's method) vs greedy with
conditioned draws.
