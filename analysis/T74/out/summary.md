# T74 results (multivariate-probit 0.3.6, 2 threads, Q = 32, DIM = 6, 300 tested)

secs = optimizer wall time (median over seeds); true q-PI = reference chance at least one of the batch beats the bestseller by the margin (mean); gap = best true q-PI over arms (same seed) minus this arm's (mean); overclaim = the arm's own final q-PI minus the true one (mean, max).

| arm | secs | iters | true q-PI | gap | overclaim mean | overclaim max |
|---|---|---|---|---|---|---|
| engine high | 5.6 | 20 | 0.2297 | 0.0602 | +0.0758 | +0.0883 |
| engine highest | 12.3 | 18 | 0.2386 | 0.0513 | +0.0355 | +0.0644 |
| engine ovus | 3.7 | 15 | 0.2453 | 0.0446 | +0.0206 | +0.0307 |
| GHK-256 fixed | 14.3 | 100 | 0.2731 | 0.0168 | +0.0592 | +0.0788 |
| GHK-1024 fixed | 40.8 | 100 | 0.2899 | 0.0000 | +0.0241 | +0.0287 |
| draws 1024 (BoTorch-style) | 0.6 | 4 | 0.0305 | 0.2594 | +0.0021 | +0.0051 |
| draws 1024, temp 0.05 | 14.5 | 100 | 0.2549 | 0.0350 | +0.0683 | +0.0768 |
| draws 4096 (BoTorch-style) | 45.1 | 100 | 0.1748 | 0.1151 | +0.0066 | +0.0108 |
| draws 4096, temp 0.05 | 29.8 | 100 | 0.2858 | 0.0041 | +0.0324 | +0.0393 |
| engine high > highest | 13.5 | 2 | 0.2291 | 0.0608 | +0.0325 | +0.0443 |
| unreleased engine variant | 13.1 | 27 | 0.2570 | 0.0329 | +0.0408 | +0.0616 |
