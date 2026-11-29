# T72 d = 48 rerun48: business read (10 starts)

Signed off: at most a 10% chance that any SKU is delisted (P(every SKU clears the hurdle) >= 0.90).

| method | time (median) | chance any SKU delisted (mean, worst) | risk vs signed off | starts missing by > 0.5 pt | expected SKUs delisted | contribution (mean) |
|---|---|---|---|---|---|---|
| engine low | 7 s | 7.1%, 7.9% | 0.71x | 0 / 10 | 0.109 | 121.22 |
| engine high | 9 s | 7.8%, 8.2% | 0.78x | 0 / 10 | 0.169 | 121.36 |
| engine highest | 58 s | 9.7%, 10.1% | 0.97x | 0 / 10 | 0.215 | 121.66 |
| engine ovus | 34 s | 12.5%, 15.9% | 1.25x | 7 / 10 | 0.264 | 121.86 |
| GHK-256 fixed | 32 s | 12.2%, 13.9% | 1.22x | 10 / 10 | 0.255 | 121.94 |
| GHK-1024 fixed | 79 s | 10.4%, 11.2% | 1.04x | 3 / 10 | 0.221 | 121.79 |
| GHK-4096 fixed | 281 s | 10.1%, 10.2% | 1.01x | 0 / 10 | 0.216 | 121.75 |
