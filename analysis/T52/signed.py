"""Direction of the added-profit and cannibalization errors (T52 follow-up): showcase N = 1,000 and T41 uneven_r0."""
import json, numpy as np
import t52
out = {}
for world, name, mk, shelf, extra in t52.worlds():
    if name not in ("n1000", "uneven_r0"):
        continue
    sim = mk()
    rows = []
    for base, scen, li in t52.launches(shelf, extra):
        o, near, _, _ = t52.one(sim, base, scen, li, extra)
        t = {k: float(o["truth"][k][0]) for k in o["truth"]}
        rows.append({m: dict(added=(float(o[m]["added"][0]) - t["added"]) / abs(t["added"]) * 100,
                             cann=(float(o[m]["cann"][0]) - t["cann"]) / t["new"] * 100) for m in ("model", "hb_logit")})
    out[name] = {m: {k: round(float(np.mean([r[m][k] for r in rows])), 1) for k in ("added", "cann")} for m in ("model", "hb_logit")}
    print(name, out[name], flush=True)
json.dump(out, open("out/signed.json", "w"), indent=1)
