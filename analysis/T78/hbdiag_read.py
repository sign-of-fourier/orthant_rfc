"""Read hbdiag_{n}.npz: iterations, burn-in, ESS of D entries (Geyer initial monotone sequence on the post-burn-in
kept draws), per-voter acceptance; trace plots -> hbdiag_trace.png."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["Cuomo", "Lander", "Adams", "Stringer", "Myrie", "Tilson", "Blake", "Ramos", "Prince", "Bartholomew", "stop"]
iL, iC = C.index("Lander"), C.index("Cuomo")


def ess(x):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n] / (np.arange(n, 0, -1)) / x.var()
    s, prev = 0.0, np.inf
    for k in range(0, n - 1, 2):
        p = ac[k] + ac[k + 1]
        if p < 0:
            break
        p = min(p, prev)
        s += p
        prev = p
    return n / (2 * s - 1)


fig, ax = plt.subplots(3, 3, figsize=(13, 8))
for r, n in enumerate((500, 2000, 5000)):
    z = np.load(f"hbdiag_{n}.npz")
    D, keep, burn = z["D"], int(z["keep"]), int(z["burn"])
    it = np.arange(len(D)) * keep
    post = it >= burn
    dLL, dCC = D[:, iL, iL], D[:, iC, iC]
    cLC = D[:, iL, iC] / np.sqrt(dLL * dCC)
    av, tasks = z["acc_voter"], z["tasks"]
    print(f"N={n}: iterations {int(z['iters_done'])} of 20000, burn-in {burn}, kept post-burn {post.sum()} "
          f"(every {keep}), {float(z['seconds']):.0f}s, final rho {z['rho'][-1]:.3f}, mean acceptance post-burn "
          f"{z['acc'][post].mean():.3f}")
    for name, v in (("Var(u_Lander-u_Mamdani)", dLL), ("Var(u_Cuomo-u_Mamdani)", dCC), ("corr(L-M, C-M)", cLC)):
        h = v[post]
        print(f"   {name:24s} post mean {h.mean():7.3f}  first/second half {h[:len(h)//2].mean():7.3f} / "
              f"{h[len(h)//2:].mean():7.3f}  ESS {ess(h):6.0f} of {len(h)}")
    dg = np.array([ess(D[post, k, k]) for k in range(len(C))])
    print(f"   ESS of all 11 variances: min {dg.min():.0f} ({C[dg.argmin()]}), median {np.median(dg):.0f}")
    q = np.quantile(av, [0, .05, .25, .5, .75, .95, 1])
    print("   per-voter acceptance quantiles 0/5/25/50/75/95/100%:", " ".join(f"{v:.2f}" for v in q))
    for t in np.unique(tasks):
        m = tasks == t
        print(f"     voters with {t} choice task(s): {m.sum():5d}, mean acceptance {av[m].mean():.2f}")
    print(f"   voters below 0.05 acceptance: {(av < .05).sum()}, above 0.9: {(av > .9).sum()}")
    for c, (v, lab) in enumerate(((dLL, "D[Lander] = Var(u_L - u_M)"), (dCC, "D[Cuomo] = Var(u_C - u_M)"),
                                  (z["ll"], "log-likelihood"))):
        ax[r, c].plot(it, v, lw=0.5)
        ax[r, c].axvline(burn, color="k", ls=":", lw=0.8)
        ax[r, c].set_title(f"N = {n}: {lab}", fontsize=9)
fig.tight_layout()
fig.savefig("hbdiag_trace.png", dpi=110)
