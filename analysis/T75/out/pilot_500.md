# T75 pilot: pool 500, 2000 random batches, seed 0

tau 3.756; true q-PI of random batches: median 0.048, p99 0.119, max 0.141; batch max |corr| median 0.90; reference 29913 us/batch

| method | us / batch | Spearman vs truth | mean |dq-PI| | overclaim on true top 1% | recall true top 1% @ keep 5 / 10 / 25% | recall true top 5% @ keep 10 / 25% |
|---|---|---|---|---|---|---|
| independence | 1 | 0.993 | 0.0119 | +0.0528 | 0.95 / 1.00 / 1.00 | 0.99 / 1.00 |
| engine low | 97 | 0.994 | 0.0107 | +0.0467 | 0.95 / 1.00 / 1.00 | 0.99 / 1.00 |
| engine high | 143 | 0.997 | 0.0067 | +0.0198 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 |
| engine highest | 486 | 0.999 | 0.0021 | +0.0024 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 |
| OVUS | 92 | 0.999 | 0.0026 | +0.0031 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 |
| GHK-256 | 500 | 1.000 | 0.0004 | -0.0002 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 |
| GHK-1024 | 1876 | 1.000 | 0.0001 | -0.0001 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 |
| shared draws 1024 | 149 | 0.980 | 0.0054 | +0.0112 | 0.95 / 1.00 / 1.00 | 0.95 / 1.00 |
| shared draws 4096 | 672 | 0.992 | 0.0032 | -0.0015 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 |
