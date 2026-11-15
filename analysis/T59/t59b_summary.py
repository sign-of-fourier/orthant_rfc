"""T59b summary: full-taste arms (out_full.json) joined with T59's HB and diagonal arms (out.json) by (resp, fold)."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent


def main():
    a, b = json.loads((HERE / "out.json").read_text()), json.loads((HERE / "out_full.json").read_text())
    res = {}
    for name in ("camera", "electricity"):
        A = {}
        for o in a + b:
            if o["name"] != name or o["k"] < 0 or "error" in o:
                continue
            arm = {("diagonal", True): "full_diag", ("diagonal", False): "noshare_diag", ("full", True): "fullcov_shares",
                   ("full", False): "fullcov_noshares"}[(o.get("taste", "diagonal"), o["shares_on"])]
            for i, r in enumerate(o["resp"]):
                e = A.setdefault((r, o["k"]), {})
                e[arm], e["hit_" + arm] = o["lp_model"][i], o["hit_model"][i]
                if "lp_hb" in o:
                    e["hb"], e["hit_hb"] = o["lp_hb"][i], o["hit_hb"][i]
        arms = ("full_diag", "noshare_diag", "fullcov_shares", "fullcov_noshares", "hb")
        A = {k: e for k, e in A.items() if all(x in e for x in arms)}

        def paired(x, y):
            per = {}
            for (r, k), e in A.items():
                per[r] = per.get(r, 0.0) + e[x] - e[y]
            v = np.array(list(per.values()))
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) * np.sqrt(len(v))
            return [round(float(v.sum()), 1), round(float(v.sum() - h), 1), round(float(v.sum() + h), 1)]
        r = dict(tasks=len(A), ll={x: round(float(sum(e[x] for e in A.values())), 1) for x in arms},
                 hit={x: round(float(np.mean([e["hit_" + x] for e in A.values()])), 3) for x in arms})
        for x, y in (("fullcov_shares", "hb"), ("fullcov_noshares", "hb"), ("fullcov_shares", "fullcov_noshares"),
                     ("fullcov_shares", "full_diag"), ("fullcov_noshares", "noshare_diag")):
            r[f"{x} - {y}"] = paired(x, y)
        res[name] = r
    (HERE / "summary_b.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
