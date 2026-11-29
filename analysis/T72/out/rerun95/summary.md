# T71 results (multivariate-probit 0.3.6, 2 threads, target P >= 0.95)

secs = optimizer wall time (median over starts); rows = orthants evaluated; gap = best feasible objective over arms (same start) minus this arm's (mean; negative = above the best feasible, i.e. infeasible); P_ref = reference P(all listed) of the final design (mean, min); feasible = share with P_ref >= target - 2 SE.

| d | arm | secs | rows | iters | gap | P_ref mean | P_ref min | feasible |
|---|---|---|---|---|---|---|---|---|
| 48 | engine low | 13.7 | 39382 | 200 | 0.332 | 0.9609 | 0.9570 | 1.00 |
| 48 | engine high | 11.6 | 25511 | 138 | 0.355 | 0.9618 | 0.9603 | 1.00 |
| 48 | engine highest | 54.4 | 56357 | 178 | -0.042 | 0.9381 | 0.8560 | 0.60 |
| 48 | engine ovus | 33.2 | 76194 | 200 | -0.397 | 0.9234 | 0.8974 | 0.10 |
| 48 | GHK-1024 fixed | 73.3 | 21970 | 124 | -0.102 | 0.9462 | 0.9422 | 0.00 |
| 48 | independence | 4.8 | 18090 | 100 | 0.382 | 0.9639 | 0.9631 | 1.00 |
| 48 | draws-1024 Sobol, conditioned | 38.4 | 19642 | 106 | 0.058 | 0.9522 | 0.9521 | 1.00 |
| 48 | draws-4096 Sobol, conditioned | 116.5 | 19448 | 104 | 0.000 | 0.9504 | 0.9503 | 1.00 |
