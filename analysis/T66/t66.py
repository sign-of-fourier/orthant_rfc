"""T66: is the pairwise fit (PPL) leaving accuracy on the table? Full-likelihood panel probit by Gibbs data
augmentation (no simulated-likelihood bias) vs PPL on T39's k = 30 datasets (TEST.md).

    cd analysis/T66 && PYTHONPATH=~/projects/conjoint/src:../T39 python t66.py tiny        # local wiring check
    cd analysis/T66 && PYTHONPATH=~/projects/conjoint/src:../T39 modal run t66.py::step0   # one H1 fit, k = 30
    cd analysis/T66 && PYTHONPATH=~/projects/conjoint/src:../T39:../T63 modal run t66.py::step0b  # timing, k = 100
    cd analysis/T66 && PYTHONPATH=~/projects/conjoint/src:../T39:../T63 modal run t66.py::grid    # comparison, 10 jobs
    cd analysis/T66 && PYTHONPATH=~/projects/conjoint/src:../T39:../T63 python t66.py summary     # out/summary.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import t39

HERE = Path(__file__).resolve().parent

try:
    import modal
    app = modal.App("orthant-rfc-t66")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3",
                          "multivariate-probit==0.2.3")
             .add_local_python_source("conjoint", "t39", "t63"))
except ImportError:
    app = None


def _iw(rng, df, S):
    """Inverse-Wishart(df, S) draw."""
    from scipy.stats import invwishart
    return invwishart.rvs(df=df, scale=S, random_state=rng)


def _tn(m, s, y, g):
    """Draw z ~ N(m, s^2) truncated to z > 0 (y = 1) or z <= 0 (y = 0), inverse-CDF on the stable side."""
    import torch
    u = torch.rand(m.shape, dtype=m.dtype, generator=g).clamp(1e-300, 1.0)
    a = m / s                                                     # P(z > 0) = Phi(a)
    up = -torch.special.ndtri((u * torch.special.ndtr(a)).clamp_min(1e-300))    # x > -a, x = (z - m) / s
    dn = torch.special.ndtri((u * torch.special.ndtr(-a)).clamp_min(1e-300))    # x <= -a
    return m + s * torch.where(y > 0, up, dn)


def fit_gibbs(logp, Y, sweeps=20000, burn=None, keep=100, seed=0, trace_every=500, log=None, px=True):
    """Panel MVP U = alpha + b * logp + eta_n + eps_nt, eta ~ N(0, Om), eps ~ N(0, Sigma), y = 1(U > 0).
    Unidentified sampler (Sigma unrestricted), each kept draw rescaled so R = cor(Sigma) has a unit diagonal
    (Edwards & Allenby 2003; bayesm rmvpGibbs). px=True (default since step 0c): Sigma is kept at a unit diagonal
    (Sigma = R) and drawn by parameter-expanded data augmentation with a marginally uniform prior on R (Talhouk,
    Doucet & Murphy 2012): d_j^2 ~ IG((k + 1) / 2, (R^-1)_jj / 2), W = eps D, Sigma ~ IW(k + 1 + NT, I + W'W),
    R = cor(Sigma). The priors then act on the identified scale. Returns posterior means and kept draws of the
    identified alpha, b, Om, R."""
    import torch
    dt = torch.float64
    N, T, k = Y.shape
    burn = sweeps // 2 if burn is None else burn
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    lp = torch.as_tensor(logp, dtype=dt).reshape(N * T, k)
    y = torch.as_tensor(Y, dtype=dt).reshape(N * T, k)
    person = torch.arange(N).repeat_interleave(T)
    Sl, Sll = lp.sum(0), lp.T @ lp
    rate = y.mean(0).clamp(0.01, 0.99)
    alpha, b = torch.special.ndtri(rate), torch.full((k,), -1.0, dtype=dt)
    Sig, Om = torch.eye(k, dtype=dt), 0.1 * torch.eye(k, dtype=dt)
    eta = torch.zeros(N, k, dtype=dt)
    U = alpha + b * lp + torch.where(y > 0, 0.5, -0.5)
    nu0, S0 = k + 3, torch.eye(k, dtype=dt)
    prior_prec = 1e-2                                              # beta ~ N(0, 100 I)
    draws, trace = [], []
    t0 = time.time()
    for it in range(sweeps):
        P = torch.cholesky_inverse(torch.linalg.cholesky(Sig))
        M = alpha + b * lp + eta[person]
        Rz = U - M
        for j in range(k):                                         # latent utilities, one item at a time
            pj = P[:, j]
            cm = M[:, j] - (Rz @ pj - Rz[:, j] * pj[j]) / pj[j]
            uj = _tn(cm, 1 / pj[j].sqrt(), y[:, j], g)
            Rz[:, j] = uj - M[:, j]
            U[:, j] = uj
        E = U - alpha - b * lp                                     # eta_n | rest
        Sn = torch.zeros(N, k, dtype=dt).index_add_(0, person, E)
        V = torch.cholesky_inverse(torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Om)) + T * P))
        Lv = torch.linalg.cholesky(V)
        eta = (Sn @ P) @ V + torch.randn(N, k, dtype=dt, generator=g) @ Lv.T
        Z = U - eta[person]                                        # (alpha, b) | rest: GLS with Sigma
        A = torch.cat([torch.cat([N * T * P, P * Sl[None, :]], 1),
                       torch.cat([Sl[:, None] * P, P * Sll], 1)], 0) + prior_prec * torch.eye(2 * k, dtype=dt)
        PZ = Z @ P
        rhs = torch.cat([PZ.sum(0), (lp * PZ).sum(0)])
        La = torch.linalg.cholesky(A)
        mean = torch.cholesky_solve(rhs[:, None], La)[:, 0]
        beta = mean + torch.linalg.solve_triangular(La.T, torch.randn(2 * k, 1, dtype=dt, generator=g), upper=True)[:, 0]
        alpha, b = beta[:k], beta[k:]
        Om = torch.as_tensor(_iw(rng, nu0 + N, (S0 + eta.T @ eta).numpy()), dtype=dt).reshape(k, k)
        Eps = U - alpha - b * lp - eta[person]
        if px:
            rjj = P.diagonal().numpy()
            d = np.sqrt(rjj / 2 / rng.gamma((k + 1) / 2, 1.0, k))
            W = Eps * torch.as_tensor(d, dtype=dt)
            Sx = torch.as_tensor(_iw(rng, k + 1 + N * T, (S0 + W.T @ W).numpy()), dtype=dt).reshape(k, k)
            sx = Sx.diagonal().sqrt()
            Sig = Sx / torch.outer(sx, sx)
        else:
            Sig = torch.as_tensor(_iw(rng, nu0 + N * T, (S0 + Eps.T @ Eps).numpy()), dtype=dt).reshape(k, k)
        if it >= burn and (it - burn) % keep == 0 or (it % trace_every == 0):
            sd = Sig.diagonal().sqrt()
            ident = dict(alpha=(alpha / sd).numpy(), b=(b / sd).numpy(), Om=(Om / torch.outer(sd, sd)).numpy(),
                         R=(Sig / torch.outer(sd, sd)).numpy())
            if it >= burn and (it - burn) % keep == 0:
                draws.append(ident)
            if it % trace_every == 0:
                trace.append(dict(it=it, sec=time.time() - t0, alpha_mean=float(ident["alpha"].mean()),
                                  om_diag=float(np.diag(ident["Om"]).mean()), b_mean=float(ident["b"].mean()),
                                  sig_scale=float(sd.mean())))
                if log:
                    log(json.dumps(trace[-1]))
    mean = {key: np.mean([d[key] for d in draws], 0) for key in ("alpha", "b", "Om", "R")}
    return dict(**{k_: v.tolist() for k_, v in mean.items()}, seconds=time.time() - t0, sweeps=sweeps,
                n_draws=len(draws), trace=trace,
                draws={key: np.stack([d[key] for d in draws]).astype(np.float32) for key in ("alpha", "Om", "R")})


def score_fit(kind, k, N, rep, res, S=t39.S_MODEL):
    """T39's scoring for the posterior-mean fit (common random numbers with T39's arms), plus buy-rate bias and
    taste share; and the posterior-predictive version (people spread over the kept draws)."""
    tdec = t39.truth_decisions(kind, k)
    anchor = int(tdec["anchor"])
    rng = np.random.default_rng(t39.seed_of("model", kind, k, N, rep))
    Ym = t39.sample_probit(res["alpha"], res["Om"], res["R"], S, t39.V_VISITS, rng)
    dec = t39.decisions(Ym, anchor)
    out = {"point": t39.score(dec, tdec)}
    out["point"]["buy_rate_bias_pts"] = float(100 * (dec["marg"] - tdec["marg"]).mean())
    if kind != "HLC":
        out["point"].update(t39.share_recovery(np.asarray(res["Om"]), np.asarray(res["R"]), kind, k))
    d = res["draws"]
    D = len(d["alpha"])
    per = S // D
    rng = np.random.default_rng(t39.seed_of("model", kind, k, N, rep))
    Yp = np.concatenate([t39.sample_probit(d["alpha"][i], d["Om"][i], d["R"][i], per, t39.V_VISITS, rng)
                         for i in range(D)])
    dec = t39.decisions(Yp, anchor)
    out["predictive"] = t39.score(dec, tdec)
    out["predictive"]["buy_rate_bias_pts"] = float(100 * (dec["marg"] - tdec["marg"]).mean())
    return out


def job(kind="H1", k=30, N=1000, rep=0, sweeps=20000):
    logp, Y = t39.make_data(kind, k, N, rep)                       # T39's dataset, same seed
    res = fit_gibbs(logp, Y, sweeps=sweeps, log=lambda s: print(s, flush=True))
    sc = score_fit(kind, k, N, rep, res)
    draws = res.pop("draws")
    return dict(kind=kind, k=k, N=N, rep=rep, fit=res, scores=sc,
                om_diag_sd=float(np.diagonal(draws["Om"], axis1=1, axis2=2).mean(1).std()))


# --- comparison on T63's H3 datasets (TEST.md "Comparison") ----------------------------------------------------
CELLS = ((100, 1000), (60, 300))
OUT = HERE / "out"
T63_SCORES = HERE.parent / "T63" / "out" / "scores"


def grid_job(k, N, rep, sweeps=10000, kind="H3"):
    import t63
    t0 = time.time()
    logp_all, Y_all = t63.make_data(kind, k, N, rep)
    logp, Y = logp_all[:, :t39.T_MENUS], Y_all[:, :t39.T_MENUS]
    res = fit_gibbs(logp, Y, sweeps=sweeps, burn=sweeps // 2, keep=50, trace_every=1000,
                    log=lambda x: print(x, flush=True))
    rng_t = np.random.default_rng(t39.seed_of("truth", kind, k))
    Yt = t39.truth_sample(kind, k, t39.S_TRUTH, t39.V_VISITS, rng_t)
    anchor = int(np.argmax(Yt[:, 0].mean(0)))
    tdec = t63.decisions(Yt, anchor)
    rng = np.random.default_rng(t39.seed_of("model", kind, k, N, rep))
    Ym = t39.sample_probit(res["alpha"], res["Om"], res["R"], t39.S_MODEL, t39.V_VISITS, rng)
    dec = t63.decisions(Ym, anchor)
    sc = t39.score(dec, tdec) if k <= 60 else t63.score_greedy(dec, tdec, (Yt[:, 0], Yt.any(1)))
    sc["buy_rate_bias_pts"] = float(100 * (dec["marg"] - tdec["marg"]).mean())
    sc.update(t39.share_recovery(np.asarray(res["Om"]), np.asarray(res["R"]), kind, k))
    sc["om_diag"] = float(np.diag(res["Om"]).mean())
    sc["om_diag_true"] = float(np.diag(t39.truth(kind, k)["Om"]).mean())
    return dict(arm="Gibbs", kind=kind, k=k, N=N, rep=rep, seconds_fit=res["seconds"],
                seconds_total=time.time() - t0, trace=res["trace"], **sc)


def summary():
    decs = [d for d, _ in t39.DECISIONS]
    L = ["# T66 comparison: Gibbs vs PPL on T63's H3 datasets\n"]
    for k, N in CELLS:
        rows = []
        for rep in range(5):
            f = OUT / "scores" / f"H3_{k}_{N}_{rep}_Gibbs.json"
            if not f.exists():
                L.append(f"- missing: k={k} rep={rep}")
                continue
            g = json.loads(f.read_text())
            if "error" in g:
                L.append(f"- failed: k={k} rep={rep}: {g['error'][:120]}")
                continue
            rows.append((g, json.loads((T63_SCORES / f"H3_{k}_{N}_{rep}_PPL.json").read_text())))
        L.append(f"\n## k = {k}, N = {N} ({len(rows)} datasets)\n")
        if len(rows) < 2:
            continue
        res = []
        for d in decs:
            diff = [p[f"{d}_regret_pct"] - g[f"{d}_regret_pct"] for g, p in rows]
            res.append((d, *t39._paired(diff), sum(p[f"{d}_regret_pct"] > t39.MATERIAL for g, p in rows),
                        sum(g[f"{d}_regret_pct"] > t39.MATERIAL for g, p in rows)))
        adj = t39._holm([r[4] for r in res])
        L.append("| decision | PPL - Gibbs regret | 95% CI | p | Holm p | material flips PPL / Gibbs | call |")
        L.append("|---|---|---|---|---|---|---|")
        for (d, m, lo, hi, p, fp, fg), a in zip(res, adj):
            if a < 0.05 and m > 0:
                call = "MATERIAL WIN" if (m > 0.5 or (fp > 0 and fg <= 0.9 * fp)) else "WIN"
            elif a < 0.05 and m < 0:
                call = "LOSE"
            elif abs(m) < 0.1:
                call = "TIE"
            else:
                call = "inconclusive"
            L.append(f"| {d} | {m:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.3g} | {a:.3g} | {fp} / {fg} | {call} |")
        mg = np.mean([np.mean([g[f"{d}_regret_pct"] for d in decs]) for g, p in rows])
        mp = np.mean([np.mean([p[f"{d}_regret_pct"] for d in decs]) for g, p in rows])
        m, lo, hi, pv = t39._paired([np.mean([p[f"{d}_regret_pct"] - g[f"{d}_regret_pct"] for d in decs]) for g, p in rows])
        L.append(f"\nMean regret over decisions: Gibbs {mg:.2f}, PPL {mp:.2f}; PPL - Gibbs {m:+.2f} [{lo:+.2f}, {hi:+.2f}], p {pv:.3g}\n")
        L.append("| |dP| pts | Gibbs | PPL | PPL - Gibbs | 95% CI | p |")
        L.append("|---|---|---|---|---|---|")
        for key in ("marg_mae_pts", "joint2_mae_pts", "joint3_mae_pts", "xjoint_mae_pts"):
            m, lo, hi, pv = t39._paired([p[key] - g[key] for g, p in rows])
            L.append(f"| {key} | {np.mean([g[key] for g, p in rows]):.3f} | {np.mean([p[key] for g, p in rows]):.3f} | "
                     f"{m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {pv:.3g} |")
        L.append(f"\nGibbs: buy-rate bias {np.mean([g['buy_rate_bias_pts'] for g, p in rows]):+.2f} pts; Om diagonal "
                 f"{', '.join(f'{g['om_diag']:.3f}' for g, p in rows)} "
                 f"(truth {rows[0][0]['om_diag_true']:.2f}); taste share "
                 f"{np.mean([g['taste_share'] for g, p in rows]):.3f} (truth {rows[0][0]['taste_share_true']:.3f}); "
                 f"fit seconds {np.mean([g['seconds_fit'] for g, p in rows]):.0f}")
    text = "\n".join(L)
    (OUT / "summary.md").write_text(text)
    print(text)


if app is not None:
    @app.function(image=image, cpu=4, memory=8192, timeout=2400, retries=0)
    def step0_remote(kind, sweeps):
        import torch
        torch.set_num_threads(4)
        return job(kind, sweeps=sweeps)

    @app.local_entrypoint()
    def step0(sweeps: int = 20000):
        """One H1 fit at k = 30, N = 1,000 (T39 rep 0). 1 Modal CPU container, 2,400 s timeout, no retries."""
        r = step0_remote.remote("H1", sweeps)
        (HERE / "out_step0.json").write_text(json.dumps(r, indent=1))
        ppl = json.loads((HERE.parent / "T39" / "out" / "scores" / "H1_30_1000_0.json").read_text())
        keys = ("marg_mae_pts", "joint2_mae_pts", "xjoint_mae_pts", "taste_share", "om_off_mae", "r_off_mae")
        print("seconds", round(r["fit"]["seconds"]), "draws", r["fit"]["n_draws"])
        for arm, sc in (("Gibbs point", r["scores"]["point"]), ("Gibbs predictive", r["scores"]["predictive"]),
                        ("PPL", ppl["PPL"]), ("PMVP", ppl["PMVP"])):
            print(arm, {x: round(sc[x], 3) for x in keys + ("buy_rate_bias_pts",) if x in sc})

    @app.function(image=image, cpu=4, memory=8192, timeout=1400, retries=0)
    def step0b_remote(sweeps):
        """Timing at k = 100, N = 1,000 on T63's H3 rep 0 dataset (first 10 menus, as T63's arms)."""
        import torch

        import t63
        torch.set_num_threads(4)
        logp, Y = t63.make_data("H3", 100, 1000, 0)
        logp, Y = logp[:, :t39.T_MENUS], Y[:, :t39.T_MENUS]
        res = fit_gibbs(logp, Y, sweeps=sweeps, burn=sweeps // 2, keep=100, trace_every=250,
                        log=lambda x: print(x, flush=True))
        tr = t39.truth("H3", 100)
        return dict(seconds=res["seconds"], sec_per_sweep=res["seconds"] / sweeps, trace=res["trace"],
                    om_diag_truth=float(np.diag(tr["Om"]).mean()))

    @app.local_entrypoint()
    def step0b(sweeps: int = 2000):
        """1 Modal CPU container, 1,400 s timeout, no retries: maximum 1,400 x $0.0000702 = $0.098."""
        r = step0b_remote.remote(sweeps)
        (HERE / "out_step0b.json").write_text(json.dumps(r, indent=1))
        print("seconds", round(r["seconds"]), "per sweep", round(r["sec_per_sweep"], 3), "Om diag truth",
              r["om_diag_truth"])

    @app.function(image=image, cpu=4, memory=8192, timeout=2400, retries=0)
    def step0c_remote(sweeps):
        """Scale-fixed fit at k = 100 on T63's H3 rep 0, scored as T63's arms (greedy TURF, common random numbers,
        truth decisions recomputed with T63's seed)."""
        import torch

        import t63
        torch.set_num_threads(4)
        kind, k, N, rep = "H3", 100, 1000, 0
        logp_all, Y_all = t63.make_data(kind, k, N, rep)
        logp, Y = logp_all[:, :t39.T_MENUS], Y_all[:, :t39.T_MENUS]
        res = fit_gibbs(logp, Y, sweeps=sweeps, burn=sweeps // 2, keep=50, trace_every=500,
                        log=lambda x: print(x, flush=True))
        rng_t = np.random.default_rng(t39.seed_of("truth", kind, k))
        Yt = t39.truth_sample(kind, k, t39.S_TRUTH, t39.V_VISITS, rng_t)
        anchor = int(np.argmax(Yt[:, 0].mean(0)))
        tdec = t63.decisions(Yt, anchor)
        rng = np.random.default_rng(t39.seed_of("model", kind, k, N, rep))
        Ym = t39.sample_probit(res["alpha"], res["Om"], res["R"], t39.S_MODEL, t39.V_VISITS, rng)
        dec = t63.decisions(Ym, anchor)
        sc = t63.score_greedy(dec, tdec, (Yt[:, 0], Yt.any(1)))
        sc["buy_rate_bias_pts"] = float(100 * (dec["marg"] - tdec["marg"]).mean())
        sc.update(t39.share_recovery(np.asarray(res["Om"]), np.asarray(res["R"]), kind, k))
        res.pop("draws")
        return dict(seconds=res["seconds"], sec_per_sweep=res["seconds"] / sweeps, trace=res["trace"], scores=sc,
                    om_diag_fit=float(np.diag(res["Om"]).mean()), om_diag_truth=float(np.diag(t39.truth(kind, k)["Om"]).mean()))

    @app.local_entrypoint()
    def step0c(sweeps: int = 10000):
        """1 Modal CPU container, 2,400 s timeout, no retries: maximum 2,400 x $0.0000702 = $0.17."""
        r = step0c_remote.remote(sweeps)
        (HERE / "out_step0c.json").write_text(json.dumps(r, indent=1))
        ppl = json.loads((HERE.parent / "T63" / "out" / "scores" / "H3_100_1000_0_PPL.json").read_text())
        keys = ("marg_mae_pts", "joint2_mae_pts", "xjoint_mae_pts")
        print("seconds", round(r["seconds"]), "Om diag fit / truth", round(r["om_diag_fit"], 3), r["om_diag_truth"])
        print("Gibbs", {x: round(v, 3) for x, v in r["scores"].items() if not x.endswith("flip")})
        print("PPL  ", {x: round(ppl[x], 3) for x in ppl if x.endswith(("mae_pts", "regret_pct"))})

    @app.function(image=image, cpu=4, memory=8192, timeout=2400, retries=0)
    def grid100(job):
        import torch
        torch.set_num_threads(4)
        return grid_job(*job)

    @app.function(image=image, cpu=4, memory=8192, timeout=600, retries=0)
    def grid60(job):
        import torch
        torch.set_num_threads(4)
        return grid_job(*job)

    @app.local_entrypoint()
    def grid():
        """10 containers; timeouts 2,400 s (k = 100) and 600 s (k = 60), no retries: maximum $1.05."""
        (OUT / "scores").mkdir(parents=True, exist_ok=True)
        calls = []
        for k, N in CELLS:
            for rep in range(5):
                f = OUT / "scores" / f"H3_{k}_{N}_{rep}_Gibbs.json"
                if not f.exists():
                    calls.append(((k, N, rep), f, (grid100 if k == 100 else grid60).spawn((k, N, rep))))
        print(f"spawned {len(calls)}", flush=True)
        for job, f, c in calls:
            try:
                r = c.get()
            except Exception as e:
                r = dict(arm="Gibbs", k=job[0], N=job[1], rep=job[2], error=f"{type(e).__name__}: {str(e)[:300]}")
            f.write_text(json.dumps(r, indent=1))
            print(json.dumps({x: r.get(x) for x in ("k", "rep", "seconds_total", "error")}), flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["summary"]:
    summary()


if __name__ == "__main__" and sys.argv[1:] == ["tiny"]:
    import torch
    torch.set_num_threads(1)
    logp, Y = t39.make_data("H1", 30, 200, 0)
    res = fit_gibbs(logp, Y, sweeps=300, burn=200, keep=10, trace_every=100, log=print)
    tr = t39.truth("H1", 30)
    print("sec/sweep", res["seconds"] / 300, "draws", res["n_draws"])
    print("alpha err", np.abs(np.asarray(res["alpha"]) - tr["alpha"]).mean(),
          "Om diag", np.diag(res["Om"]).mean(), "truth", np.diag(tr["Om"]).mean(),
          "R off", np.abs(np.asarray(res["R"]) - tr["R"])[~np.eye(30, dtype=bool)].mean())
