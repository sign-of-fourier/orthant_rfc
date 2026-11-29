# T71 results (multivariate-probit 0.3.6, 2 threads, target P >= 0.90)

secs = optimizer wall time (median over starts); rows = orthants evaluated; gap = best feasible objective over arms (same start) minus this arm's (mean; negative = above the best feasible, i.e. infeasible); P_ref = reference P(all listed) of the final design (mean, min); feasible = share with P_ref >= target - 2 SE.

| d | arm | secs | rows | iters | gap | P_ref mean | P_ref min | feasible |
|---|---|---|---|---|---|---|---|---|
| 48 | engine low | 6.9 | 19109 | 98 | 0.434 | 0.9288 | 0.9207 | 1.00 |
| 48 | engine high | 8.9 | 20030 | 110 | 0.298 | 0.9219 | 0.9178 | 1.00 |
| 48 | engine highest | 57.8 | 60188 | 200 | -0.004 | 0.9026 | 0.8986 | 0.90 |
| 48 | engine ovus | 34.2 | 78667 | 200 | -0.204 | 0.8754 | 0.8405 | 0.10 |
| 48 | GHK-256 fixed | 32.1 | 29828 | 190 | -0.282 | 0.8785 | 0.8611 | 0.00 |
| 48 | GHK-1024 fixed | 79.4 | 24298 | 145 | -0.129 | 0.8958 | 0.8880 | 0.00 |
| 48 | GHK-4096 fixed | 281.0 | 23183 | 137 | -0.091 | 0.8993 | 0.8984 | 0.10 |
