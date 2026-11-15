"""T58 world (revised 2026-11-14, before any arm ran: purchase sequences identify lasting tastes, not within-trip
switching, so tastes are calibrated and switching is a condition): the 19 refrigerated-juice products (out/category.json) and a truth calibrated to the real category.

Truth (per shopper n, occasion t, product j with brand / type / size levels a(j)):
    u = b0 + sum_a [b_a(level) + z_n,a(level) + e_nt,a(level)] + (b_p + h_n) price + e_ntj,     none: b_none + w_n + e_nt0
  plus a lasting taste for the product itself, variance L_own (habit: real households repeat the exact SKU more than
  its brand / type / size explain; no arm models it);
  z: lasting taste per level, variance L_a (calibrated);  e_a: per-trip shock per level (switching), variance
  s_a * TVAR, s the condition;  e_ntj own shock, the rest of the error variance TVAR.
Calibrated (calibrate()): b (attribute means, none) to the real unit shares and a 15% none share; b_p to the
real own-price response; L_brand, L_type, L_size to the real switch-within-brand / type / size rates (the repeat
rate is reported, not matched: L_own = 0).
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TVAR = math.pi ** 2 / 6
ATTRS = ("brand", "type", "size")
NONE_SHARE = 0.15
PRICE_SD_FRAC = 0.3          # price sensitivity varies across people: sd = 0.3 x |mean| (T41 used 0.25)
NONE_SD = 1.0


def category():
    return json.loads((HERE / "out/category.json").read_text())


def levels():
    prods = category()["products"]
    lv = {}
    for a in ATTRS:
        seen = []
        for p in sorted(prods, key=lambda p: -p["units"]):
            if p[a] not in seen:
                seen.append(p[a])
        lv[a] = seen
    lv["size"] = [s for s in ("under 64 oz", "64 oz", "over 64 oz") if s in lv["size"]]
    return lv


def shelf():
    """combos (19, 3) level indices, base prices, real shares."""
    prods, lv = category()["products"], levels()
    combos = np.array([[lv[a].index(p[a]) for a in ATTRS] for p in prods])
    return combos, np.array([p["regular"] for p in prods]), np.array([p["share"] for p in prods])


def n_levels():
    lv = levels()
    return tuple(len(lv[a]) for a in ATTRS)


class Truth:
    """theta = dict(b_lv: {attr: (L,)}, b_p, b_none, L: {attr}, alpha)."""

    def __init__(self, th):
        self.th = th

    def persistent(self, rng, R):
        """per-shopper lasting part: level utilities {attr: (R, L)}, price coef (R,), none (R,)."""
        th = self.th
        z = {a: np.asarray(th["b_lv"][a]) + math.sqrt(th["L"][a]) * rng.standard_normal((R, len(th["b_lv"][a])))
             for a in ATTRS}
        bp = th["b_p"] * (1 + PRICE_SD_FRAC * rng.standard_normal(R))
        bp = np.minimum(bp, 0.0)
        w = th["b_none"] + NONE_SD * rng.standard_normal(R)
        own = math.sqrt(th["L"].get("own", 0.0)) * rng.standard_normal((R, th["n_products"]))
        return z, bp, w, own

    def own_var(self):
        return TVAR * (1 - sum(self.th["s"].get(a, 0.0) for a in ATTRS))

    def occasion(self, rng, pers, combos, prices):
        """(R, C) product utilities and (R,) none for one occasion."""
        z, bp, w, own = pers
        R = len(bp)
        U = bp[:, None] * prices[None] + own[:, :len(combos)] if own.shape[1] >= len(combos) else bp[:, None] * prices[None]
        for i, a in enumerate(ATTRS):
            sh = z[a] + math.sqrt(self.th["s"].get(a, 0.0) * TVAR) * rng.standard_normal(z[a].shape)
            U = U + sh[:, combos[:, i]]
        U = U + math.sqrt(max(self.own_var(), 1e-9)) * rng.standard_normal((R, len(combos)))
        return U, w + math.sqrt(TVAR) * rng.standard_normal(R)


def shares(truth, combos, prices, R, seed):
    rng = np.random.default_rng(seed)
    U, u0 = truth.occasion(rng, truth.persistent(rng, R), combos, prices)
    k = np.where(U.max(1) > u0, U.argmax(1), len(combos))
    return np.bincount(k, minlength=len(combos) + 1) / R


def moments(truth, combos, prices, R, seed):
    rng = np.random.default_rng(seed)
    pers = truth.persistent(rng, R)
    picks = []
    for _ in range(2):
        U, u0 = truth.occasion(rng, pers, combos, prices)
        picks.append(np.where(U.max(1) > u0, U.argmax(1), -1))
    a, b = picks
    m = (a >= 0) & (b >= 0)
    a, b = a[m], b[m]
    sw = a != b
    out = dict(repeat_same_product=float((~sw).mean()))
    for i, at in enumerate(ATTRS):
        out[f"switch_same_{at}"] = float((combos[a[sw], i] == combos[b[sw], i]).mean())
    return out


def elasticity(truth, combos, prices, s_real, R, seed):
    """share-weighted own-price elasticity: +5% on one product at a time, common random numbers."""
    base = shares(truth, combos, prices, R, seed)
    el = []
    for j in range(len(combos)):
        p = prices.copy()
        p[j] *= 1.05
        s = shares(truth, combos, p, R, seed)
        el.append((math.log(max(s[j], 1e-9)) - math.log(max(base[j], 1e-9))) / math.log(1.05))
    return float(np.sum(np.array(el) * s_real))


CONDITIONS = {"none": {}, "shared": dict(type=0.25, brand=0.20, size=0.05)}     # within-trip error shares
