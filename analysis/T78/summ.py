"""T78 main-run summary: main.jsonl -> per size x version x dropped candidate, mean error per model (among candidates,
the H1 primary metric, and over all destinations) and the paired difference probit - each HB arm with a 95% CI
(t over the splits).

    python summ.py [main.jsonl]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

MODELS = ["model", "hb_logit", "hb_fc", "hb_rfc", "hb_rfc_oracle", "logit"]
LABEL = {"model": "probit", "hb_logit": "HB SoP", "hb_fc": "HB FC", "hb_rfc": "HB RFC", "hb_rfc_oracle": "RFC orc",
         "logit": "logit"}


def ci(d):
    d = np.asarray(d)
    if len(d) < 2:
        return float(d.mean()), np.nan, np.nan
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def main(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    g = defaultdict(list)
    for r in rows:
        j = r["job"]
        g[(j["n_train"], j["cut"], j["x"].split()[-1])].append(r)
    for metric in ("cand", "mae"):
        print(f"\n== {metric}: mean abs error, pts ==")
        print(f"{'N':>5} {'ver':7} {'drop':8} {'n':>2} " + " ".join(f"{LABEL[m]:>8}" for m in MODELS)
              + "   probit-HB SoP [95% CI]      probit-HB FC [95% CI]   probit<HB fits")
        for (n, cut, x), rs in sorted(g.items(), key=lambda k: (k[0][0], k[0][1], k[0][2])):
            e = {m: [100 * r["errors"][m][metric] for r in rs if m in r["errors"]] for m in MODELS}
            d1 = ci(np.array(e["model"]) - np.array(e["hb_logit"]))
            d2 = ci(np.array(e["model"]) - np.array(e["hb_fc"]))
            best_hb = np.minimum.reduce([np.array(e[m]) for m in ("hb_logit", "hb_fc", "hb_rfc", "hb_rfc_oracle")])
            wins = int((np.array(e["model"]) < best_hb).sum())
            print(f"{n:5d} {'blind' if cut else 'holdout':7} {x:8} {len(rs):2d} "
                  + " ".join(f"{np.mean(e[m]):8.2f}" for m in MODELS)
                  + f"   {d1[0]:+5.2f} [{d1[1]:+5.2f}, {d1[2]:+5.2f}]   {d2[0]:+5.2f} [{d2[1]:+5.2f}, {d2[2]:+5.2f}]"
                  + f"   {wins}/{len(rs)}")
    sd = defaultdict(list)
    for r in rows:
        if r["info"].get("rfc"):
            sd["tuned"].append(r["info"]["rfc"]["sd_tuned"])
            sd["oracle"].append(r["info"]["rfc"]["sd_oracle"])
    print("\nRFC sd chosen:", {k: dict(zip(*np.unique(v, return_counts=True))) for k, v in sd.items()})
    print("float64 retries:", sum(r["info"].get("dtype") == "float64" for r in rows), "of", len(rows))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "main.jsonl")
