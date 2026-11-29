# T71 results (multivariate-probit 0.3.6, 2 threads, target P >= 0.90)

secs = optimizer wall time (median over starts); rows = orthants evaluated; gap = best feasible objective over arms (same start) minus this arm's (mean; negative = above the best feasible, i.e. infeasible); P_ref = reference P(all listed) of the final design (mean, min); feasible = share with P_ref >= target - 2 SE.

| d | arm | secs | rows | iters | gap | P_ref mean | P_ref min | feasible |
|---|---|---|---|---|---|---|---|---|
| 16 | engine low | 2.5 | 40293 | 200 | 0.125 | 0.9004 | 0.8999 | 0.33 |
| 16 | engine high | 3.8 | 43725 | 200 | 0.237 | 0.9004 | 0.9004 | 1.00 |
| 16 | engine highest | 1.5 | 5940 | 84 | 0.014 | 0.9002 | 0.9002 | 1.00 |
| 16 | engine smooth | 1.5 | 5742 | 71 | 0.056 | 0.8999 | 0.8999 | 0.33 |
| 16 | engine ovus | 3.2 | 28677 | 200 | 0.196 | 0.8976 | 0.8967 | 0.00 |
| 16 | GHK-256 fixed | 1.7 | 6171 | 78 | 0.139 | 0.8999 | 0.8992 | 0.67 |
| 16 | GHK-1024 fixed | 7.3 | 7788 | 116 | 0.130 | 0.9003 | 0.9001 | 1.00 |
| 16 | engine high, Plackett grad | 13.1 | 219885 | 200 | 0.251 | 0.9010 | 0.9005 | 1.00 |
| 16 | MC 10,000 fixed | 57.2 | 46101 | 200 | 0.297 | 0.7008 | 0.5924 | 0.00 |
| 32 | engine low | 1.9 | 10855 | 79 | 0.018 | 0.9110 | 0.9060 | 1.00 |
| 32 | engine high | 2.5 | 10920 | 78 | 0.015 | 0.9149 | 0.9067 | 1.00 |
| 32 | engine highest | 6.0 | 10855 | 80 | 0.010 | 0.9132 | 0.9014 | 1.00 |
| 32 | engine smooth | 7.6 | 10660 | 78 | 0.000 | 0.9125 | 0.9005 | 1.00 |
| 32 | engine ovus | 4.4 | 18330 | 99 | 0.096 | 0.9089 | 0.9035 | 1.00 |
| 32 | GHK-256 fixed | 6.9 | 10790 | 80 | 0.011 | 0.9136 | 0.9029 | 1.00 |
| 32 | GHK-1024 fixed | 21.6 | 10660 | 76 | 0.009 | 0.9130 | 0.9010 | 1.00 |
| 32 | engine high, Plackett grad | 11.7 | 90988 | 78 | 0.019 | 0.9108 | 0.9063 | 1.00 |
| 32 | MC 10,000 fixed | 52.2 | 28015 | 122 | 0.354 | 0.8965 | 0.8955 | 0.00 |
| 48 | engine low | 8.7 | 26287 | 154 | 0.053 | 0.9229 | 0.9144 | 1.00 |
| 48 | engine high | 8.9 | 22698 | 117 | 0.089 | 0.9219 | 0.9143 | 1.00 |
| 48 | engine highest | 21.5 | 22213 | 119 | 0.077 | 0.9148 | 0.9037 | 1.00 |
| 48 | engine smooth | 32.2 | 20758 | 107 | 0.046 | 0.9119 | 0.8995 | 0.33 |
| 48 | engine ovus | 28.4 | 64893 | 200 | 0.049 | 0.9137 | 0.9002 | 1.00 |
| 48 | GHK-256 fixed | 22.4 | 22213 | 119 | 0.033 | 0.9112 | 0.8976 | 0.33 |
| 48 | GHK-1024 fixed | 64.3 | 19885 | 101 | 0.043 | 0.9116 | 0.8991 | 0.33 |
| 48 | engine high, Plackett grad | 65.9 | 273064 | 119 | 0.034 | 0.9219 | 0.9143 | 1.00 |
