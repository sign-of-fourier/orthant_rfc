"""T79 100-SKU world: T25's prep and LC-MNL with the top 100 soft-drink SKUs (instead of 60), decision-1 clusters.
    python analysis/T79/w100.py      -> out/w100/prep.npz, out/w100/lc_c{0,1}.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "T25"))
import t25  # noqa: E402

t25.J = 100
t25.OUT = HERE / "out" / "w100"
t25.OUT.mkdir(parents=True, exist_ok=True)
if not (t25.OUT / "prep.npz").exists():
    t25.prep()
d = np.load(t25.OUT / "prep.npz", allow_pickle=True)
a0 = t25.pooled_a0()
for c in range(int(d["k"])):
    m = t25.lc_best(*t25.cluster_data(d, c), 10, a0=a0)
    mm = t25.merge_small(m)
    t25.log(f"cluster {c}: ll {m['ll']:.1f}; merged {mm['merged']}; weights {np.sort(mm['w'])[::-1].round(3).tolist()}")
    (t25.OUT / f"lc_c{c}.json").write_text(json.dumps(dict(a=mm["a"].tolist(), b=mm["b"].tolist(),
                                                            w=mm["w"].tolist(), merged=mm["merged"]), indent=1))
