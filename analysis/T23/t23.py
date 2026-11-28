"""T23 · Expedia hotel shelves (ICDM 2013): mixed MNP with crossed error components vs MNL, nested logit, mixed logit
and mixed logit + RFC-S. Design: TEST.md.

    python analysis/T23/t23.py prep        # out/arrays.npz from out/sample_A.parquet (local)
    python analysis/T23/t23.py local       # MNL and nested logit (local CPU)
    python analysis/T23/t23_modal.py ...    # mixed logit and MVP on Modal GPU (paid; quote first)

Sample A: randomized-order searches that ended in a booking (15,845 shelves, 5-38 hotels each). The outcome is
which displayed hotel was booked, given a booking. Features are relative to the shelf. Split by date: Nov-Mar train,
April tunes RFC-S, May-June holdout.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SEED = 23
JMAX = 38
FEAT = ["lp_rel", "star", "star_na", "review", "review_na", "chain", "loc1", "loc2", "loc2_na", "promo",
        "lp_x_stay", "lp_x_kids", "star_x_adults"]       # historical price dropped: missing for 0.4% of hotels
                                                           # before May 2013 and 49% after (a recording change)
RANDOM = ["lp_rel", "star", "review", "chain", "loc1", "loc2", "promo"]   # features with a taste sd
BANDS = ["star", "chain", "loc_band", "price_band"]                      # shared error components (+ iid)
P = len(FEAT)


def prep():
    D = pd.read_parquet(OUT / "sample_A.parquet").sort_values(["srch_id", "prop_id"])
    g = D.groupby("srch_id")
    lp = np.log(D.price_usd.clip(lower=1))
    D["lp_rel"] = (lp - lp.groupby(D.srch_id).transform("median")).clip(-2, 2)
    st = D.prop_starrating.fillna(0)
    D["star_na"] = (st == 0).astype(float)
    D["star"] = np.where(st == 0, 0, st - 3)
    rv = D.prop_review_score
    D["review_na"] = (rv.isna() | (rv == 0)).astype(float)
    D["review"] = np.where(D.review_na == 1, 0, rv.fillna(4) - 4)
    D["chain"] = D.prop_brand_bool.astype(float)
    D["loc1"] = D.prop_location_score1 - g.prop_location_score1.transform("mean")
    l2 = D.prop_location_score2
    D["loc2_na"] = l2.isna().astype(float)
    D["loc2"] = (l2 - l2.groupby(D.srch_id).transform("mean")).fillna(0) * 10
    D["promo"] = D.promotion_flag.astype(float)
    h = D.prop_log_historical_price
    D["hist_na"] = (h.isna() | (h == 0)).astype(float)
    D["hist_gap"] = np.where(D.hist_na == 1, 0, (lp - h).clip(-2, 2))
    D["lp_x_stay"] = D.lp_rel * np.log(D.srch_length_of_stay.clip(1, 30))
    D["lp_x_kids"] = D.lp_rel * (D.srch_children_count > 0)
    D["star_x_adults"] = D.star * (D.srch_adults_count >= 2)
    D["star_lvl"] = st.astype(int)
    D["loc_band"] = g.prop_location_score1.rank(pct=True).pipe(lambda r: np.minimum((r * 3).astype(int), 2))
    D["price_band"] = D.groupby("srch_id").lp_rel.rank(pct=True).pipe(lambda r: np.minimum((r * 3).astype(int), 2))

    ids = D.srch_id.unique()
    n = len(ids)
    X = np.zeros((n, JMAX, P), np.float32)
    mask = np.zeros((n, JMAX), bool)
    band = np.full((n, JMAX, len(BANDS)), -1, np.int16)
    y = np.zeros(n, np.int16)
    pos = D.groupby("srch_id").cumcount().values
    row = np.repeat(np.arange(n), D.groupby("srch_id").size().values)
    X[row, pos] = D[FEAT].values
    mask[row, pos] = True
    band[row, pos] = D[["star_lvl", "chain", "loc_band", "price_band"]].values
    y[row[D.booking_bool.values == 1]] = pos[D.booking_bool.values == 1]
    month = pd.to_datetime(D.groupby("srch_id").date_time.first()).dt.month.values
    split = np.where(np.isin(month, [5, 6]), 2, np.where(month == 4, 1, 0))     # 0 train, 1 tune, 2 holdout
    np.savez_compressed(OUT / "arrays.npz", X=X, mask=mask, band=band, y=y, split=split, srch_id=ids)
    print(f"{n} shelves; train {np.sum(split == 0)}, tune {np.sum(split == 1)}, holdout {np.sum(split == 2)}; "
          f"hotels per shelf median {np.median(mask.sum(1)):.0f}")


def load():
    z = np.load(OUT / "arrays.npz")
    return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------- pooled logits (local)

def mnl_logp(X, mask, b):
    V = np.where(mask, X @ b, -np.inf)
    return V - logsumexp(V, 1, keepdims=True)


def mnl_fit(X, mask, y):
    n = len(y)

    def f(b):
        lp = mnl_logp(X, mask, b)
        p = np.exp(lp)
        gr = (X[np.arange(n), y] - np.einsum("nj,njp->np", p, X)).sum(0)
        return -lp[np.arange(n), y].sum(), -gr
    return minimize(f, np.zeros(P), jac=True, method="BFGS").x


def nl_logp(X, mask, nest, b, lam):
    """Nested logit, nests = star level (the best single tree), one dissimilarity lam for all nests."""
    V = np.where(mask, X @ b, -np.inf)
    out = np.full(V.shape, -np.inf)
    ivs = []
    for k in range(6):
        m = mask & (nest == k)
        Vk = np.where(m, V / lam, -np.inf)
        iv = logsumexp(Vk, 1)
        ivs.append(np.where(m.any(1), lam * iv, -np.inf))
        out = np.where(m, Vk - iv[:, None], out)
    top = np.stack(ivs, 1)
    lt = top - logsumexp(top, 1, keepdims=True)
    return out + np.take_along_axis(lt, np.clip(nest, 0, 5).astype(int), 1)


def nl_fit(X, mask, nest, y, b0):
    n = len(y)

    def f(th):
        return -nl_logp(X, mask, nest, th[:P], 1 / (1 + np.exp(-th[P])))[np.arange(n), y].sum()
    r = minimize(f, np.r_[b0, 2.0], method="L-BFGS-B")
    return r.x[:P], float(1 / (1 + np.exp(-r.x[P])))


def local():
    import json
    A = load()
    tr = A["split"] == 0
    X, mask, y, nest = A["X"][tr].astype(float), A["mask"][tr], A["y"][tr], A["band"][tr, :, 0]
    b = mnl_fit(X, mask, y)
    bn, lam = nl_fit(X, mask, nest, y, b)
    json.dump(dict(mnl=b.tolist(), nl=bn.tolist(), nl_lambda=lam, feat=FEAT), open(OUT / "local.json", "w"), indent=1)
    print("MNL", dict(zip(FEAT, np.round(b, 3))))
    print("NL lambda", round(lam, 3))


if __name__ == "__main__":
    {"prep": prep, "local": local}[sys.argv[1]]()
