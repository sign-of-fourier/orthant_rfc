# T72 d = 48 rerun95: business read (10 starts)

Signed off: at most a 5% chance that any SKU is delisted (P(every SKU clears the hurdle) >= 0.95).

| method | time (median) | chance any SKU delisted (mean, worst) | risk vs signed off | starts missing by > 0.5 pt | expected SKUs delisted | contribution (mean) |
|---|---|---|---|---|---|---|
| engine low | 14 s | 3.9%, 4.3% | 0.78x | 0 / 10 | 0.056 | 120.56 |
| engine high | 12 s | 3.8%, 4.0% | 0.76x | 0 / 10 | 0.064 | 120.54 |
| engine highest | 54 s | 6.2%, 14.4% | 1.24x | 4 / 10 | 0.132 | 120.93 |
| engine ovus | 33 s | 7.7%, 10.3% | 1.53x | 8 / 10 | 0.145 | 121.29 |
| GHK-1024 fixed | 73 s | 5.4%, 5.8% | 1.08x | 4 / 10 | 0.098 | 120.99 |
| independence | 5 s | 3.6%, 3.7% | 0.72x | 0 / 10 | 0.051 | 120.51 |
| draws-1024 Sobol, conditioned | 38 s | 4.8%, 4.8% | 0.96x | 0 / 10 | 0.086 | 120.83 |
| draws-4096 Sobol, conditioned | 117 s | 5.0%, 5.0% | 0.99x | 0 / 10 | 0.090 | 120.89 |
