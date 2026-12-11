import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hbdiag_read import ess, C, iL, iC
fig, ax = plt.subplots(2, 3, figsize=(13, 6))
for r, name in enumerate(("blind", "holdout")):
    z = np.load(f"hblong_{name}.npz")
    D, keep, burn = z["D"], int(z["keep"]), int(z["burn"])
    it = np.arange(len(D)) * keep
    post = it >= burn
    print(f"{name}: iterations {int(z['iters_done'])}, burn {burn}, {float(z['seconds']):.0f}s, acceptance post {z['acc'][post].mean():.3f}")
    for lab, v in (("Var(u_L-u_M)", D[:, iL, iL]), ("Var(u_C-u_M)", D[:, iC, iC]),
                   ("corr(L-M,C-M)", D[:, iL, iC] / np.sqrt(D[:, iL, iL] * D[:, iC, iC]))):
        q = [v[(it >= a) & (it < a + 25000)].mean() for a in range(0, 200000, 25000)]
        print(f"   {lab:14s} mean by 25k block: " + " ".join(f"{x:7.1f}" for x in q) + f"   ESS post {ess(v[post]):.0f}/{post.sum()}")
    av, t = z["acc_voter"], z["tasks"]
    print("   acceptance by tasks:", " ".join(f"{k}:{av[t == k].mean():.2f}" for k in np.unique(t)))
    e = z["err"]
    print(f"   Mamdani transfers, among candidates / all: last 100k draws {100*e[0]:.2f} / {100*e[1]:.2f};  first 10k post-burn {100*e[2]:.2f} / {100*e[3]:.2f}")
    for c, (v, lab) in enumerate(((D[:, iL, iL], "Var(u_L - u_M)"), (D[:, iC, iC], "Var(u_C - u_M)"), (z["ll"], "log-lik"))):
        ax[r, c].plot(it, v, lw=0.5); ax[r, c].axvline(burn, color="k", ls=":", lw=0.8)
        ax[r, c].set_title(f"{name}, N = 5,000: {lab}", fontsize=9)
fig.tight_layout(); fig.savefig("hblong_trace.png", dpi=110)
