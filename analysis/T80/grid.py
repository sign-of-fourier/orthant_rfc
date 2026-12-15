"""T80 grid model: IEEE 24-bus RTS, DC power flow, PTDF from B, LODF rank-k contingency flows,
affine response to Gaussian wind / load forecast error, and the orthant encoding of two-sided limits.

Everything is affine in w = [wind errors (6) ; load errors (17)] (MW), w ~ N(0, Sigma_w):
    f_c(w) = f0_c + G_c w          (monitored branch flows, contingency c; c = () is the base case)
Two-sided limit |f| <= L becomes two one-sided rows:
     G w <= L - f0      ("forward" side)
    -G w <= L + f0      ("reverse" side)
so the event is {A w <= b} with A = [G; -G], b = [L - f0; L + f0], and the orthant problem is
P(Y <= b), Y = A w ~ N(0, A Sigma_w A^T) -- dimension 2 x (monitored rows), rank <= 23, and the
two rows of one branch are exactly -1 correlated.
"""
import itertools
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import pandapower as pp  # noqa: E402
import pandapower.networks as pn  # noqa: E402

WIND_BUSES_1IDX = (3, 5, 7, 16, 21, 23)
SBASE = 100.0


def build(wind_mw=150.0, wind_sd_frac=0.15, rho=0.7, load_sd_frac=0.03, emerg=1.2):
    net = pn.case24_ieee_rts()
    wb = [b - 1 for b in WIND_BUSES_1IDX]
    for b in wb:
        pp.create_sgen(net, b, p_mw=wind_mw, controllable=False, name="wind")
    pp.rundcopp(net)
    nb = len(net.bus)
    slack = int(net.ext_grid.bus.iloc[0])  # bus 13 (1-indexed), the standard RTS reference

    # branches: 33 lines + 5 transformers, reactance in pu on 100 MVA, rating in MW (= MVA, DC)
    ln, tr = net.line, net.trafo
    vn = net.bus.vn_kv.values
    x_ln = ln.x_ohm_per_km.values * ln.length_km.values / (vn[ln.from_bus.values] ** 2 / SBASE)
    x_tr = tr.vk_percent.values / 100.0 * SBASE / tr.sn_mva.values
    fr = np.r_[ln.from_bus.values, tr.hv_bus.values]
    to = np.r_[ln.to_bus.values, tr.lv_bus.values]
    x = np.r_[x_ln, x_tr]
    tap = net._ppc["branch"][:, 8].real
    # pandapower's own DC branch model (x in pu, times the off-nominal tap, 1.02-1.03 on the transformers);
    # the line values agree with x_ln to ~1e-3 relative, the flow check below is exact
    x = net._ppc["branch"][:, 3].real * np.where(tap == 0, 1.0, tap)
    rate = np.r_[np.sqrt(3) * vn[ln.from_bus.values] * ln.max_i_ka.values, tr.sn_mva.values]
    nl = len(x)
    Cinc = np.zeros((nl, nb))
    Cinc[np.arange(nl), fr] = 1.0
    Cinc[np.arange(nl), to] = -1.0
    Bf = Cinc / x[:, None]
    Bbus = Cinc.T @ Bf
    keep = np.arange(nb) != slack
    H = np.zeros((nl, nb))
    H[:, keep] = Bf[:, keep] @ np.linalg.inv(Bbus[np.ix_(keep, keep)])  # PTDF, MW per MW
    Phi = H @ Cinc.T  # branch-to-branch transfer PTDF: flow on l per unit transfer across k's terminals

    # base injections from the OPF result
    p0 = np.zeros(nb)
    for tab, res in ((net.gen, net.res_gen), (net.sgen, net.res_sgen), (net.ext_grid, net.res_ext_grid)):
        np.add.at(p0, tab.bus.values, res.p_mw.values)
    np.add.at(p0, net.load.bus.values, -net.res_load.p_mw.values)
    f0 = H @ p0
    f_pp = np.r_[net.res_line.p_from_mw.values, net.res_trafo.p_hv_mw.values]
    assert np.abs(f0 - f_pp).max() < 1e-6, np.abs(f0 - f_pp).max()

    # participation factors: dispatchable units (not wind, not the 0 MW synchronous condenser), by capacity
    units = []
    for tab in (net.gen, net.sgen, net.ext_grid):
        for _, r in tab.iterrows():
            if r.get("name") == "wind" or r.max_p_mw <= 0:
                continue
            units.append((int(r.bus), float(r.max_p_mw)))
    alpha = np.zeros(nb)
    for b, cap in units:
        alpha[b] += cap
    alpha /= alpha.sum()

    # w -> bus injection: wind error enters at its bus, load error leaves at its bus, alpha absorbs the sum
    lb = net.load.bus.values
    nw, nld = len(wb), len(lb)
    E = np.zeros((nb, nw + nld))
    E[wb, np.arange(nw)] = 1.0
    E[lb, nw + np.arange(nld)] = -1.0
    imbalance = np.r_[np.ones(nw), -np.ones(nld)]  # net injection added by w
    E -= np.outer(alpha, imbalance)
    G0 = H @ E  # base-case flow sensitivity

    sw = wind_sd_frac * wind_mw * np.ones(nw)
    Rw = rho * np.ones((nw, nw)) + (1 - rho) * np.eye(nw)
    sl = load_sd_frac * net.load.p_mw.values
    Sigma = np.zeros((nw + nld, nw + nld))
    Sigma[:nw, :nw] = np.outer(sw, sw) * Rw
    Sigma[nw:, nw:] = np.diag(sl**2)

    return dict(net=net, nb=nb, nl=nl, slack=slack, fr=fr, to=to, x=x, rate=rate, H=H, Phi=Phi,
                p0=p0, f0=f0, G0=G0, E=E, alpha=alpha, Sigma=Sigma, emerg=emerg, m=nw + nld)


def contingencies(g, k):
    """All k-branch outages that leave the network connected (I - Phi_OO nonsingular)."""
    out = []
    for O in itertools.combinations(range(g["nl"]), k):
        M = np.eye(k) - g["Phi"][np.ix_(O, O)]
        if abs(np.linalg.det(M)) > 1e-8:
            out.append(O)
    return out


def post_flows(g, O):
    """Rank-k LODF update: f_post = f + Phi[:,O] (I - Phi_OO)^{-1} f_O, for flow offsets and sensitivities.
    Returns (monitored branch indices, f0_c, G_c)."""
    O = list(O)
    mon = np.setdiff1d(np.arange(g["nl"]), O)
    if not O:
        return mon, g["f0"], g["G0"]
    T = g["Phi"][:, O] @ np.linalg.inv(np.eye(len(O)) - g["Phi"][np.ix_(O, O)])
    f0c = g["f0"] + T @ g["f0"][O]
    Gc = g["G0"] + T @ g["G0"][O]
    return mon, f0c[mon], Gc[mon]


def assemble(g, ks=(1,), screen_z=8.0):
    """Stack base case + all contingencies with k in ks into {A w <= b}.  Rows whose standardized limit
    b / sd exceeds screen_z are dropped for every method alike (each drops at most Phi(-screen_z)).
    Returns dict with A (n x m), b, cont id per row, branch per row, side per row, dropped-mass bound."""
    blocks = [((), 1.0)] + [(O, g["emerg"]) for k in ks for O in contingencies(g, k)]
    S = g["Sigma"]
    A, b, cid, br, side = [], [], [], [], []
    names = []
    for c, (O, lim) in enumerate(blocks):
        mon, f0c, Gc = post_flows(g, O)
        L = lim * g["rate"][mon]
        A += [Gc, -Gc]
        b += [L - f0c, L + f0c]
        cid += [c] * (2 * len(mon))
        br += list(mon) * 2
        side += [1] * len(mon) + [-1] * len(mon)
        names.append(O)
    A, b = np.vstack(A), np.concatenate(b)
    cid, br, side = np.array(cid), np.array(br), np.array(side)
    sd = np.sqrt(np.einsum("ij,jk,ik->i", A, S, A))
    z = np.where(sd > 1e-9, b / np.maximum(sd, 1e-12), np.where(b >= 0, np.inf, -np.inf))
    if np.any(z == -np.inf):
        raise ValueError("deterministic violation in a zero-variance row")
    from scipy.special import ndtr
    keep = z < screen_z
    return dict(A=A[keep], b=b[keep], cid=cid[keep], br=br[keep], side=side[keep], z=z[keep],
                n_all=len(b), n_cont=len(blocks), conts=names,
                dropped_bound=float(ndtr(-z[~keep]).sum()), Sigma=S)
