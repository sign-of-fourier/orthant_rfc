"""Step 0 addendum: control = the champion (top fitted conversions), where the next test is open."""
import json, sys
from itertools import combinations
import numpy as np
sys.path.insert(0, ".")
import t44
sim = t44.load(); shelf = sim.design.meta["shelf"]
t44.PRODUCTS = shelf; t44.SKUS = [(p["brand"], p["flavor"], p["pack"]) for p in shelf]
t44.NAMES = [f"{b} {f} {k.split()[0]}" for b, f, k in t44.SKUS]
pm, ph, pt = t44.conversions(sim)
order = np.argsort(-pm[0]); out = []
for rank in (0, 1, 2):
    c = int(order[rank]); cand = [j for j in range(20) if j != c]
    for dl in (0.0, 0.005):
        W = pm[1:, cand] > pm[1:, [c]] + dl; own = W.mean(0); tw = pt[cand] > pt[c] + dl
        for k in (2, 3, 4):
            best, bv = max(((s, W[:, s].any(1).mean()) for s in combinations(range(19), k)), key=lambda x: x[1])
            top = tuple(np.argsort(-own, kind="stable")[:k])
            row = dict(control=t44.NAMES[c], rank=rank, delta=dl, k=k, in_reach=int(((own > .05) & (own < .95)).sum()),
                       true_winners=int(tw.sum()), joint=[t44.NAMES[cand[i]] for i in best], joint_p=float(bv),
                       topk=[t44.NAMES[cand[i]] for i in top], topk_p=float(W[:, list(top)].any(1).mean()),
                       joint_holds=bool(tw[list(best)].any()), topk_holds=bool(tw[list(top)].any()),
                       own=sorted([round(float(x), 3) for x in own if x > .01], reverse=True))
            out.append(row)
            print(f"ctl#{rank} {row['control']} d={dl} k={k}: reach {row['in_reach']} truewin {row['true_winners']} | "
                  f"joint {row['joint_p']:.3f} {row['joint']} hold={row['joint_holds']} | top {row['topk_p']:.3f} "
                  f"{row['topk']} hold={row['topk_holds']} | own>1% {row['own']}")
json.dump(out, open("out/step0_champion.json", "w"), indent=1)
print("truth top 4:", [(t44.NAMES[i], round(pt[i], 4)) for i in np.argsort(-pt)[:4]])
print("model top 4:", [(t44.NAMES[i], round(pm[0, i], 4), round(pm[1:, i].std(), 4)) for i in order[:4]])
