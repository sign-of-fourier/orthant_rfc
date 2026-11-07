import numpy as np

def big(mu, C, R=2_000_000, seed=99):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(C + 1e-12 * np.eye(len(C)))
    a, b = np.zeros(len(mu)), np.zeros(len(mu) - 1)
    for k in range(0, R, 50_000):
        U = mu + rng.standard_normal((50_000, len(mu))) @ L.T
        a += np.bincount(U.argmax(1), minlength=len(mu))
        b += np.bincount(U[:, 1:].argmax(1), minlength=len(mu) - 1)
    p, p2 = a / R, b / R
    # noise: product 0's choosers n0 = R p0; diversion is a multinomial over them -> TV noise ~ sum sqrt(d(1-d)/n0)/2 * sqrt(2/pi)
    return p, p2

