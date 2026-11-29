# T71 results (multivariate-probit 0.3.6, 2 threads, target P >= 0.90)

secs = optimizer wall time (median over starts); rows = orthants evaluated; gap = best feasible objective over arms (same start) minus this arm's (mean; negative = above the best feasible, i.e. infeasible); P_ref = reference P(all listed) of the final design (mean, min); feasible = share with P_ref >= target - 2 SE.

| d | arm | secs | rows | iters | gap | P_ref mean | P_ref min | feasible |
|---|---|---|---|---|---|---|---|---|
| 16 | engine low | 0.5 | 3630 | 57 | 0.166 | 0.9215 | 0.9185 | 1.00 |
| 16 | engine high | 0.6 | 3498 | 56 | 0.110 | 0.9115 | 0.9098 | 1.00 |
| 16 | engine highest | 1.1 | 3498 | 54 | 0.043 | 0.9037 | 0.9022 | 1.00 |
| 16 | engine smooth | 1.1 | 3201 | 48 | 0.055 | 0.8988 | 0.8971 | 0.00 |
| 16 | engine ovus | 0.7 | 3762 | 60 | 0.018 | 0.9016 | 0.9014 | 1.00 |
| 16 | GHK-256 fixed | 1.2 | 3432 | 51 | -0.022 | 0.8990 | 0.8958 | 0.67 |
| 16 | GHK-1024 fixed | 3.8 | 3795 | 61 | -0.004 | 0.9001 | 0.8999 | 0.67 |
| 32 | engine low | 2.6 | 11310 | 92 | 0.351 | 0.9234 | 0.9234 | 1.00 |
| 32 | engine high | 2.8 | 10595 | 81 | 0.229 | 0.9155 | 0.9155 | 1.00 |
| 32 | engine highest | 6.4 | 10920 | 90 | 0.052 | 0.9048 | 0.9048 | 1.00 |
| 32 | engine smooth | 10.9 | 14300 | 91 | -0.085 | 0.8902 | 0.8898 | 0.00 |
| 32 | engine ovus | 7.8 | 28015 | 197 | -0.014 | 0.8999 | 0.8956 | 0.67 |
| 32 | GHK-256 fixed | 8.6 | 12805 | 107 | -0.074 | 0.8938 | 0.8885 | 0.00 |
| 32 | GHK-1024 fixed | 22.4 | 10985 | 91 | -0.013 | 0.8998 | 0.8990 | 0.67 |
| 48 | engine low | 6.7 | 18527 | 86 | 0.482 | 0.9263 | 0.9207 | 1.00 |
| 48 | engine high | 8.6 | 19303 | 80 | 0.382 | 0.9215 | 0.9191 | 1.00 |
| 48 | engine highest | 54.9 | 56745 | 200 | 0.000 | 0.9024 | 0.9009 | 1.00 |
| 48 | engine smooth | 116.9 | 75078 | 200 | -0.467 | 0.8380 | 0.8210 | 0.00 |
| 48 | engine ovus | 34.5 | 78085 | 200 | -0.248 | 0.8716 | 0.8567 | 0.00 |
| 48 | GHK-256 fixed | 32.6 | 30943 | 195 | -0.250 | 0.8793 | 0.8760 | 0.00 |
| 48 | GHK-1024 fixed | 75.7 | 23377 | 144 | -0.106 | 0.8942 | 0.8880 | 0.00 |
