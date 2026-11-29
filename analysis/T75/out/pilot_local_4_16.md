# T75 local pilot: 2000 moves of 4-16 recipes around T74's optimum (seed 0)

base true q-PI 0.4024; candidates: median 0.3735, p99 0.3971, max 0.4023 (0 beat the base); max |corr| median 0.99, share >= 0.97 0.89

| method | us / batch | Spearman | overclaim on true top 1% | recall true top 1% @ keep 1 / 5 / 10% | regret of #1 | regret of best of top 10 (by truth) |
|---|---|---|---|---|---|---|
| independence | 1 | 0.699 | +0.4170 | 0.05 / 0.35 / 0.70 | 0.0169 | 0.0015 |
| engine low | 172 | 0.520 | +0.2615 | 0.10 / 0.40 / 0.45 | 0.0134 | 0.0067 |
| engine high | 239 | 0.806 | +0.0733 | 0.45 / 0.70 / 0.80 | 0.0015 | 0.0015 |
| engine highest | 679 | 0.646 | +0.0626 | 0.15 / 0.40 / 0.45 | 0.0143 | 0.0052 |
| OVUS | 97 | 0.943 | +0.0069 | 0.45 / 0.90 / 0.95 | 0.0015 | 0.0000 |
| GHK-256 | 495 | 0.984 | -0.0020 | 0.40 / 0.95 / 1.00 | 0.0066 | 0.0000 |
| GHK-1024 | 1851 | 0.997 | -0.0002 | 0.85 / 1.00 / 1.00 | 0.0000 | 0.0000 |
