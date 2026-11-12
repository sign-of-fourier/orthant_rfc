"""T55: claims / concept tests, the ordered-probit model vs raw top box (TEST.md). Modal CPU (the box is busy).

    cd analysis/T55 && MODAL_PROFILE=markshipman4273 PYTHONPATH=~/projects/conjoint/src modal run t55.py
    python t55.py summary
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONDS = ("random", "uneven", "full")
SURVEYS = 20

try:
    import modal

    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("choson-t55")
except ImportError:                                     # summary only
    app = None


def survey(cond, seed):
    import pandas as pd
    from conjoint.concept import simulate as sim

    rng = np.random.default_rng([55, CONDS.index(cond), seed])
    t = sim.truth_params()
    if cond == "random":
        return sim.simulate(rng, N=300, per=4)
    if cond == "full":
        return sim.simulate(rng, N=150, per=8, assign=np.tile(np.arange(8), (150, 1)))
    # uneven: claims 1-4 shown more to people with high appeal scale use
    N, J, M = 300, 8, 3
    a = rng.multivariate_normal(np.zeros(M), t["Sa"], size=N)
    p = 1 / (1 + np.exp(-a[:, 0] / math.sqrt(t["Sa"][0, 0])))
    Le = np.linalg.cholesky(t["Re"])
    rows = []
    for i in range(N):
        nA = rng.binomial(4, p[i])
        items = list(rng.choice(4, nA, replace=False)) + list(4 + rng.choice(4, 4 - nA, replace=False))
        rng.shuffle(items)
        for pos, j in enumerate(items, 1):
            y = t["mu"][j] + a[i] + Le @ rng.standard_normal(M)
            for m in range(M):
                rows.append((i + 1, sim.CLAIMS[j], sim.METRICS[m], int(np.searchsorted(t["tau"], y[m]) + 1), pos))
    return pd.DataFrame(rows, columns=["resp", "item", "metric", "rating", "position"])


def score(cond, seed):
    import time
    from conjoint.concept import simulate as sim
    from conjoint.concept.data import ConceptData
    from conjoint.concept.run import run

    t0 = time.time()
    D = ConceptData.from_long(survey(cond, seed))
    res, _, _ = run(D, log=lambda *_: None)
    truth = np.array(sim.truth_summary()["top_box"])                       # (J, M) in CLAIMS order
    idx = [sim.CLAIMS.index(x) for x in res["meta"]["items"]]
    T = truth[idx]
    out = dict(cond=cond, seed=seed, seconds=time.time() - t0, converged=res["fit"]["converged"])
    for k in ("model", "raw"):
        est = np.array([[it["metrics"][m][k]["top"]["est"] for m in sim.METRICS] for it in res["items"]])
        lo = np.array([[it["metrics"][m][k]["top"]["lo"] for m in sim.METRICS] for it in res["items"]])
        hi = np.array([[it["metrics"][m][k]["top"]["hi"] for m in sim.METRICS] for it in res["items"]])
        right = wrong = 0
        lead = 0
        for mi, m in enumerate(sim.METRICS):
            beats = res["metrics"][m]["beats" if k == "model" else "raw_beats"]
            J = len(idx)
            for a in range(J):
                for b in range(a + 1, J):
                    if b in beats[a]:
                        right += T[a, mi] > T[b, mi]; wrong += T[a, mi] < T[b, mi]
                    elif a in beats[b]:
                        right += T[b, mi] > T[a, mi]; wrong += T[b, mi] < T[a, mi]
            lead += int(est[:, mi].argmax() == T[:, mi].argmax())
        n_pairs = len(sim.METRICS) * len(idx) * (len(idx) - 1) // 2
        out[k] = dict(mae=float(np.abs(est - T).mean()), cover=float(((lo <= T) & (T <= hi)).mean()),
                      width=float((hi - lo).mean()), right=right / n_pairs, wrong=wrong / n_pairs,
                      lead=lead / len(sim.METRICS))
    return out


if app is not None:
    @app.function(image=image, cpu=4, memory=4096, timeout=1800)
    def one(cond, seed):
        return score(cond, seed)

    @app.local_entrypoint()
    def main(surveys: int = SURVEYS):
        calls = [one.spawn(c, s) for c in CONDS for s in range(surveys)]
        out = []
        for c in calls:
            try:
                out.append(c.get())
            except Exception as e:                                         # keep the others
                print("survey failed:", type(e).__name__, str(e)[:200], flush=True)
        (HERE / "out.json").write_text(json.dumps(out, indent=1))
        summary(out)


def ci(x):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / math.sqrt(len(x))
    return [round(float(x.mean()), 4), round(float(x.mean() - 1.96 * se), 4), round(float(x.mean() + 1.96 * se), 4)]


def summary(out):
    res = {}
    for c in CONDS:
        rs = [r for r in out if r["cond"] == c]
        if not rs:
            continue
        o = dict(n=len(rs), seconds=round(float(np.mean([r["seconds"] for r in rs])), 1),
                 converged=sum(r["converged"] for r in rs))
        for q, better in (("mae", "lower"), ("cover", "nearer 0.95"), ("width", "lower"), ("right", "higher"),
                          ("wrong", "lower"), ("lead", "higher")):
            o[q] = dict(model=ci([r["model"][q] for r in rs]), raw=ci([r["raw"][q] for r in rs]),
                        diff=ci([r["model"][q] - r["raw"][q] for r in rs]), better=better)
        res[c] = o
        print(c, json.dumps(o))
    (HERE / "summary.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "summary":
    summary(json.loads((HERE / "out.json").read_text()))
