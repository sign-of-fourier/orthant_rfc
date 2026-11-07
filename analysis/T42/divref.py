"""T42 add-on: diversion reference by 2,000,000 shared-draw shoppers (exact sampling from the model; common draws for
the drop), and each arm's drop TV against it. Reuses t42's arms."""
import json, sys, time
import numpy as np
import t42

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

for J in map(int, sys.argv[1:]):
    mu, C = t42.moments(t42.shelf[:J]); mu2, C2 = t42.moments(t42.shelf[1:J])
    t = time.time(); p, p2 = big(mu, C); sec = time.time() - t
    dref = (p2 - np.delete(p, 0)) / p[0]
    n0 = 2_000_000 * p[0]
    noise = float(0.5 * np.sum(np.sqrt(np.clip(dref, 0, 1) * (1 - np.clip(dref, 0, 1)) / n0)) * np.sqrt(2 / np.pi))
    r = json.load(open(f"{t42.OUT}/J{J}.json"))
    r["divref"] = dict(R=2_000_000, seconds=sec, tv_noise=noise, same_brand=None)
    arms = {"ghk1024": lambda mu, C: t42.ghk(mu, C, 1024, 11), "engine_fast": lambda mu, C: t42.engine(mu, C, 2, True),
            "engine_o1": lambda mu, C: t42.engine(mu, C, 1), "ref65k": None, "sim100k": None}
    out = {}
    for n, f in arms.items():
        if n == "sim100k":
            q, q2 = t42.norm(t42.simulate(mu, C)[0]), t42.norm(t42.sim_drop(mu, C))
        elif n == "ref65k":
            q = t42.norm(np.mean([t42.ghk(mu, C, 16384, s) for s in range(4)], 0))
            q2 = t42.norm(np.mean([t42.ghk(mu2, C2, 16384, s) for s in range(4)], 0))
        else:
            q, q2 = t42.norm(f(mu, C)), t42.norm(f(mu2, C2))
        dv = (q2 - np.delete(q, 0)) / q[0]
        out[n] = float(0.5 * np.abs(dv - dref).sum())
    r["divref"]["drop_tv"] = out
    json.dump(r, open(f"{t42.OUT}/J{J}.json", "w"), indent=1)
    print(J, f"product 0 share {100*p[0]:.2f}%, 2M sim {sec:.0f}s, its TV noise {noise:.3f};",
          " ".join(f"{k} {v:.3f}" for k, v in out.items()), flush=True)
