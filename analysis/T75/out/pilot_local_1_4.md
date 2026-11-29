# T75 local pilot: 2000 local moves around T74's optimum (seed 0)

base true q-PI 0.4024; candidates: median 0.3964, p99 0.4029, max 0.4037 (68 beat the base); max |corr| median 0.97, share >= 0.97 0.52

| method | us / batch | Spearman | overclaim on true top 1% | recall true top 1% @ keep 1 / 5 / 10% | regret of #1 | regret of best of top 10 (by truth) |
|---|---|---|---|---|---|---|
| independence | 1 | 0.598 | +0.4249 | 0.10 / 0.45 / 0.60 | 0.0069 | 0.0029 |
| engine low | 129 | 0.399 | +0.2461 | 0.00 / 0.00 / 0.00 | 0.0031 | 0.0009 |
| engine high | 180 | 0.559 | +0.0764 | 0.25 / 0.65 / 0.75 | 0.0006 | 0.0005 |
| engine highest | 557 | 0.420 | +0.0554 | 0.00 / 0.10 / 0.10 | 0.0031 | 0.0009 |
| OVUS | 93 | 0.855 | +0.0067 | 0.20 / 0.50 / 0.80 | 0.0038 | 0.0000 |
| GHK-256 | 503 | 0.776 | -0.0037 | 0.15 / 0.30 / 0.40 | 0.0005 | 0.0005 |
| GHK-1024 | 1937 | 0.962 | -0.0015 | 0.25 / 0.80 / 1.00 | 0.0029 | 0.0000 |
