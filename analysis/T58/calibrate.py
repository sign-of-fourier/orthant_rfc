"""Calibrate the T58 truth's means and lasting tastes to the real category, per switching condition.
-> out/truth_<condition>.json

    python calibrate.py none shared
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import minimize

import world as W

R_CAL = 60_000


def design_matrix(combos, nl):
    cols = [np.ones(len(combos))]
    for i, L in enumerate(nl):
        for l in range(1, L):
            cols.append((combos[:, i] == l).astype(float))
    return np.column_stack(cols)


def unpack(v, nl):
    b_lv, k = {}, 1
    for a, L in zip(W.ATTRS, nl):
        c = float(v[0]) if a == "brand" else 0.0                # the intercept rides on every brand level
        b_lv[a] = [c] + [c + float(x) for x in v[k:k + L - 1]]
        k += L - 1
    return b_lv


def calibrate(cond, log=print):
    combos, prices, s_real = W.shelf()
    nl = W.n_levels()
    mom = W.category()["moments"]
    target = dict(repeat_same_product=mom["repeat_same_product"],
                  **{f"switch_same_{a}": mom[f"switch_same_{a}"]["observed"] for a in W.ATTRS})
    se = dict(repeat_same_product=math.sqrt(0.6 * 0.4 / mom["pairs"]),
              **{f"switch_same_{a}": mom[f"switch_same_{a}"]["se"] for a in W.ATTRS})
    el_target = mom["own_price_elasticity"]["est"]
    X = design_matrix(combos, nl)
    th = dict(b_lv={a: [0.0] * L for a, L in zip(W.ATTRS, nl)}, b_p=-1.0, b_none=0.0,
              L=dict(brand=1.6, type=3.7, size=0.6, own=0.0), s=W.CONDITIONS[cond], n_products=len(combos))
    alpha = cond
    v = np.zeros(X.shape[1])

    def fit_means(th, v, rounds=12):
        for _ in range(rounds):
            th["b_lv"] = unpack(v, nl)
            s = W.shares(W.Truth(th), combos, prices, R_CAL, 1)
            inside = s[:-1] / s[:-1].sum()
            g = np.log(s_real) - np.log(np.maximum(inside, 1e-6))
            v = v + np.linalg.lstsq(X, g, rcond=None)[0]
            th["b_none"] += math.log(W.NONE_SHARE / (1 - W.NONE_SHARE)) - math.log(min(max(s[-1], 1e-4), 1 - 1e-4) / (1 - min(max(s[-1], 1e-4), 1 - 1e-4)))
        th["b_lv"] = unpack(v, nl)
        return th, v

    def mloss(Lv, th, v):
        th = dict(th, L={a: float(math.exp(x)) for a, x in zip(W.ATTRS, Lv)} | dict(own=0.0))
        th, _ = fit_means(th, v, rounds=3)
        m = W.moments(W.Truth(th), combos, prices, R_CAL, 2)
        return sum(((m[k] - target[k]) / se[k]) ** 2 for k in target if k != "repeat_same_product")

    for it in range(3):
        th, v = fit_means(th, v)
        # price: secant on the elasticity
        e0 = W.elasticity(W.Truth(th), combos, prices, s_real, R_CAL, 3)
        th["b_p"] *= el_target / e0 if e0 < 0 else 2.0
        th, v = fit_means(th, v)
        r = minimize(mloss, [math.log(th["L"][a]) for a in W.ATTRS], args=(th, v), method="Nelder-Mead",
                     options=dict(maxiter=200, xatol=0.01, fatol=0.2))
        log(f'   moment loss {r.fun:.1f} ({r.nit} iterations)')
        th["L"] = {a: float(math.exp(x)) for a, x in zip(W.ATTRS, r.x)} | dict(own=0.0)
        th, v = fit_means(th, v)
        m = W.moments(W.Truth(th), combos, prices, R_CAL, 2)
        el = W.elasticity(W.Truth(th), combos, prices, s_real, R_CAL, 3)
        s = W.shares(W.Truth(th), combos, prices, R_CAL, 1)
        sh_err = float(100 * np.abs(s[:-1] / s[:-1].sum() - s_real).mean())
        log(f"{cond} round {it}: L {json.dumps({a: round(x, 3) for a, x in th['L'].items()})} b_p "
            f"{th['b_p']:.3f} elasticity {el:.2f} (target {el_target:.2f}) share err {sh_err:.2f} pts none {s[-1]:.3f}")
        log("   moments " + ", ".join(f"{k} {m[k]:.3f} vs {target[k]:.3f}" for k in target))
    fit = dict(moments=m, target=target, se=se, elasticity=el, elasticity_target=el_target, share_mae_pts=sh_err,
               none=float(s[-1]), shares=s.tolist(), error_shares=dict(th["s"]),
               own_share=W.Truth(th).own_var() / W.TVAR)
    out = dict(theta=th, fit=fit)
    (W.HERE / f"out/truth_{cond}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for c in sys.argv[1:]:
        calibrate(c)
