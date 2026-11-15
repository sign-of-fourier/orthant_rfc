"""T58 world from dunnhumby / 84.51 The Complete Journey: refrigerated juices and drinks.

    python category.py        # -> out/category.json (products, real shares, loyalty and price moments)

Products: the top SKUs by units, collapsed by (manufacturer, juice type, size bucket) so a product is what the
survey can describe. Moments from household purchase sequences (consecutive purchases in the category where the
product changes): share of switches that stay in the same brand / type / size, against chance (switches drawn in
proportion to shares). Price: own-price response from weekly units vs price, product fixed effects.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

HERE = Path(__file__).resolve().parent
DATA = Path.home() / "projects/orthant_rfc/data/completejourney"
CAT = "REFRGRATD JUICES/DRNKS"
TOP = 60
TYPES = {"DAIRY CASE 100% PURE JUICE - O": "100% orange", "DAIRY CASE 100% PURE JUICE OTH": "100% other",
         "DAIRY CASE JUICE DRNK UNDER 10": "juice drink", "DAIRY CASE CITRUS PNCH/OJ SUBS": "citrus punch",
         "DAIRY CASE FRUIT DRINKS (NO JU": "fruit drink"}


def oz(s):
    s = str(s).upper().strip()
    try:
        if s in ("GAL", "1 GA", "1 GAL"):
            return 128.0
        if s.endswith("OZ"):
            return float(s[:-2])
        if s.endswith("L"):
            return float(s[:-1]) * 33.814
    except ValueError:
        pass
    return np.nan


def size_bucket(o):
    return "under 64 oz" if o < 63 else "64 oz" if o < 80 else "over 64 oz"


def main():
    p = list(pyreadr.read_r(DATA / "products.rda").values())[0]
    for c in p.columns:
        if str(p[c].dtype) == "category":
            p[c] = p[c].astype(str)
    t = list(pyreadr.read_r(DATA / "transactions.rds").values())[0]
    t = t[["household_id", "basket_id", "product_id", "quantity", "sales_value", "retail_disc", "week",
           "transaction_timestamp"]]
    t = t.merge(p[p.product_category == CAT], on="product_id")
    t = t[(t.quantity > 0) & (t.sales_value > 0) & t.product_type.isin(TYPES)]
    t["oz"] = t.package_size.map(oz)
    t = t[t.oz.notna()]
    top = t.groupby("product_id").quantity.sum().nlargest(TOP).index
    t = t[t.product_id.isin(top)].copy()
    t["brand"] = np.where(t.brand == "Private", "Store brand", "Brand " + t.manufacturer_id.astype(str))
    t["type"] = t.product_type.map(TYPES)
    t["size"] = t.oz.map(size_bucket)
    t["price"] = t.sales_value / t.quantity
    t["regular"] = (t.sales_value - t.retail_disc.clip(upper=0)) / t.quantity      # retail_disc is negative
    key = ["brand", "type", "size"]
    prod = (t.groupby(key).agg(units=("quantity", "sum"), skus=("product_id", "nunique"),
                               regular=("regular", "median"), households=("household_id", "nunique"))
            .reset_index().sort_values("units", ascending=False).reset_index(drop=True))
    # brand labels A, B, ... by volume (store brand kept)
    nat = [b for b in prod.groupby("brand").units.sum().sort_values(ascending=False).index if b != "Store brand"]
    names = {b: f"Brand {chr(65 + i)}" for i, b in enumerate(nat)} | {"Store brand": "Store brand"}
    prod["brand"] = prod.brand.map(names)
    t["brand"] = t.brand.map(names)
    prod["share"] = prod.units / prod.units.sum()
    pid = {tuple(r): i for i, r in enumerate(prod[key].itertuples(index=False))}
    t["prod"] = [pid[tuple(r)] for r in t[key].itertuples(index=False)]

    # switching moments: consecutive purchase occasions per household (one product per basket: the largest)
    occ = (t.sort_values(["household_id", "transaction_timestamp"])
           .sort_values("quantity", ascending=False).drop_duplicates("basket_id")
           .sort_values(["household_id", "transaction_timestamp"]))
    prev = occ.groupby("household_id")["prod"].shift()
    pairs = pd.DataFrame(dict(a=prev, b=occ["prod"])).dropna().astype(int)
    rep = float((pairs.a == pairs.b).mean())
    sw = pairs[pairs.a != pairs.b]
    s = prod.share.to_numpy()
    mom = dict(occasions=int(len(occ)), households=int(occ.household_id.nunique()), pairs=int(len(pairs)),
               repeat_same_product=rep, switches=int(len(sw)))
    for k in key:
        lv = prod[k].to_numpy()
        same = float((lv[sw.a] == lv[sw.b]).mean())
        # chance: from product a, a switch to b != a drawn in proportion to b's share
        S = s[None, :] * (1 - np.eye(len(s)))
        S = S / S.sum(1, keepdims=True)
        chance = float((s[:, None] * S * (lv[:, None] == lv[None, :])).sum())
        se = float(np.sqrt(same * (1 - same) / len(sw)))
        mom[f"switch_same_{k}"] = dict(observed=same, se=se, chance=chance)

    # price response: log weekly units on log price, product and week fixed effects (two-way demeaning)
    w = t.groupby(["prod", "week"]).agg(units=("quantity", "sum"), rev=("sales_value", "sum")).reset_index()
    w["lp"], w["lq"] = np.log(w.rev / w.units), np.log(w.units)
    for _ in range(20):
        for g in ("prod", "week"):
            w["lp"] -= w.groupby(g).lp.transform("mean")
            w["lq"] -= w.groupby(g).lq.transform("mean")
    el = float((w.lp * w.lq).sum() / (w.lp ** 2).sum())
    res = w.lq - el * w.lp
    el_se = float(np.sqrt((res ** 2).sum() / (len(w) - 2) / (w.lp ** 2).sum()))
    mom["own_price_elasticity"] = dict(est=el, se=el_se, product_weeks=int(len(w)),
                                       note="weekly units on price, product and week effects; promotions drive "
                                            "most variation, so it mixes stockpiling and switching")
    out = dict(category=CAT, source="84.51 / dunnhumby The Complete Journey (completejourney R package 1.1.1)",
               top_skus=TOP, sku_share_of_category=None,
               products=prod.assign(regular=prod.regular.round(2)).to_dict("records"), moments=mom)
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/category.json").write_text(json.dumps(out, indent=1, default=float))
    print(prod.to_string())
    print(json.dumps(mom, indent=1))


if __name__ == "__main__":
    main()
