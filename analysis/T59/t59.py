"""T59: the switching structure on real stated-preference data (TEST.md). Modal CPU.

    PYTHONPATH=~/projects/conjoint/src modal run t59.py --datasets camera,electricity
    python t59.py summary
    PYTHONPATH=~/projects/conjoint/src python t59.py tiny        # local wiring check
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMERA = HERE.parent / "X1/out/data/camera_long.csv"
ELEC = Path("/tmp/claude-1000/-home-ubuntu-projects-conjoint/a960c1ce-738f-4c5c-ae21-4e1ed6137371/scratchpad/"
            "mlogit_pkg/mlogit/data/Electricity.rda")
FOLDS, M, HB_ITERS = 8, 512, 20000

try:
    import modal
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
             .add_local_python_source("conjoint"))
    app = modal.App("orthant-rfc-t59")
except ImportError:
    app = None


def camera_long():
    import pandas as pd
    d = pd.read_csv(CAMERA)
    brands = ["canon", "sony", "nikon", "panasonic"]
    B = d[brands].to_numpy()
    none = B.sum(1) == 0
    out = pd.DataFrame(dict(resp=d.resp, task=d.task, alt=d.alt + 1, chosen=d.chosen))
    out["brand"] = np.where(none, None, np.array([b.capitalize() for b in brands], dtype=object)[B.argmax(1)])
    for f in ["pixels", "zoom", "video", "swivel", "wifi"]:
        out[f] = np.where(none, None, np.where(d[f] == 1, "yes", "no").astype(object))
    out["price"] = np.where(none, np.nan, d.price)
    return out


def camera_design(df):
    from conjoint.cbc.design import Attribute, Design
    prices = sorted(df.price.dropna().unique().tolist())
    return Design(attributes=[Attribute("brand", ["Canon", "Sony", "Nikon", "Panasonic"])]
                  + [Attribute(f, ["no", "yes"]) for f in ["pixels", "zoom", "video", "swivel", "wifi"]]
                  + [Attribute("price", prices, kind="linear")], none=True, price="price",
                  meta=dict(study="T59 camera (bayesm)"))


def electricity_long(rda=ELEC):
    import pandas as pd
    import pyreadr
    e = list(pyreadr.read_r(str(rda)).values())[0]
    e["task"] = e.groupby("id").cumcount()
    rows = []
    for _, r in e.iterrows():
        for j in range(1, 5):
            rate = "time of day" if r[f"tod{j}"] == 1 else "seasonal" if r[f"seas{j}"] == 1 else "fixed"
            rows.append(dict(resp=int(r.id), task=int(r.task), alt=j, chosen=int(r.choice == j), rate=rate,
                             price=float(r[f"pf{j}"]), contract={0: "no contract", 1: "1 year", 5: "5 years"}[int(r[f"cl{j}"])],
                             local="yes" if r[f"loc{j}"] == 1 else "no", known="yes" if r[f"wk{j}"] == 1 else "no"))
    return pd.DataFrame(rows)


def electricity_design(df):
    from conjoint.cbc.design import Attribute, Design
    return Design(attributes=[Attribute("rate", ["fixed", "time of day", "seasonal"]),
                              Attribute("price", sorted(df.price.unique().tolist()), kind="linear"),
                              Attribute("contract", ["no contract", "1 year", "5 years"]), Attribute("local", ["no", "yes"]),
                              Attribute("known", ["no", "yes"])], none=False, meta=dict(study="T59 Electricity (mlogit)"))


SHARED = dict(camera="brand", electricity="rate")


def fold_df(df, k):
    """task k moved to the end for respondents that have it; -> df, set of respondents scored in this fold."""
    df = df.copy()
    has = set(df.loc[df.task == k, "resp"].unique())
    df.loc[df.task == k, "task"] = 10_000
    return df, has


def one_fit(name, df_json, design_dict, k, shares_on, tiny=False, taste="diagonal"):
    import time
    import pandas as pd
    import torch
    from conjoint.cbc import mnp
    from conjoint.cbc.data import CbcData
    from conjoint.cbc.design import Design
    from conjoint.cbc.run import mnp_holdout_probs, run

    torch.set_num_threads(4)
    t0 = time.time()
    import io
    df = pd.read_json(io.StringIO(df_json), orient="split")
    d = Design.from_dict(design_dict)
    cats = tuple(a.name for a in d.attributes if a.kind == "categorical")
    m, hb = (32, 500) if tiny else (M, HB_ITERS)
    spec = mnp.MnpSpec(taste=taste, shares=cats if shares_on else (), M=m, likelihood="panel")
    if k < 0:                                                    # full-data fit: estimates and LL only
        D = CbcData.from_long(df, d)
        res, _, _ = run(D, spec, hb_iters=0, holdout_last=False, log=lambda *_: None)
        es = res["params"].get("error_shares") or {}
        return dict(name=name, k=k, shares_on=shares_on, taste=taste, ll=res["fit"]["ll"], n_params=len(res["params"]["theta"]["est"]),
                    error_shares={a: v for a, v in es.items()}, warnings=res["fit"]["warnings"], seconds=time.time() - t0)
    dk, has = fold_df(df, k)
    D = CbcData.from_long(dk, d)
    res, _, arrays = run(D, spec, hb_iters=hb if (shares_on and taste == "diagonal") else 0, holdout_last=True, log=lambda *_: None)
    Df, last, ok = D.split_last()
    rows = np.flatnonzero(ok & np.isin(D.resp_ids, list(has)))
    y = D.y[rows, last[rows]]
    P = mnp_holdout_probs(D, spec, np.array(res["params"]["theta"]["est"]))[rows]
    P = np.clip(P / P.sum(1, keepdims=True), 1e-12, None)
    out = dict(name=name, k=k, shares_on=shares_on, taste=taste, resp=D.resp_ids[rows].tolist(),
               lp_model=np.log(P[np.arange(len(rows)), y]).tolist(), hit_model=(P.argmax(1) == y).tolist(),
               seconds=time.time() - t0, warnings=res["fit"]["warnings"])
    ia = [a.name for a in d.attributes].index(SHARED[name])
    prof = D.profiles[rows, last[rows], :, ia]
    am = D.alt_mask[rows, last[rows]]
    out["shared"] = [bool(len(set(p[a])) < a.sum()) for p, a in zip(prof, am)]
    if shares_on and taste == "diagonal":
        from scipy.special import logsumexp
        Xh = D.X[rows, last[rows]]
        neg = np.where(D.avail[rows, last[rows]], 0.0, -np.inf)
        Bd = arrays["hb_draws"].astype(np.float64)[:, rows]
        v = np.einsum("njp,snp->snj", Xh, Bd) + neg
        Ph = np.exp(v - logsumexp(v, 2, keepdims=True)).mean(0)
        out["lp_hb"] = np.log(np.clip(Ph[np.arange(len(rows)), y], 1e-12, None)).tolist()
        out["hit_hb"] = (Ph.argmax(1) == y).tolist()
    return out


def data(name):
    df = camera_long() if name == "camera" else electricity_long()
    d = camera_design(df) if name == "camera" else electricity_design(df)
    return df, d


if app is not None:
    @app.function(image=image, cpu=4, memory=8192, timeout=7200)
    def remote(name, df_json, design_dict, k, shares_on, taste="diagonal"):
        import traceback
        try:
            return one_fit(name, df_json, design_dict, k, shares_on, taste=taste)
        except Exception:
            return dict(name=name, k=k, shares_on=shares_on, error=traceback.format_exc())

    @app.local_entrypoint()
    def main(datasets: str = "camera,electricity", tag: str = "", folds: str = "", arms: str = "on,off", taste: str = "diagonal"):
        calls = []
        for name in datasets.split(","):
            df, d = data(name)
            js, dd = df.to_json(orient="split"), d.to_dict()
            for k in ([int(x) for x in folds.split(",")] if folds else list(range(FOLDS)) + [-1]):
                for on in [a == "on" for a in arms.split(",")]:
                    calls.append(remote.spawn(name, js, dd, k, on, taste))
        out = []
        for c in calls:
            try:
                out.append(c.get())
            except Exception as e:
                print("fit failed:", type(e).__name__, str(e)[:300], flush=True)
        (HERE / f"out{tag}.json").write_text(json.dumps(out))
        for o in out:
            if "error" in o:
                print("ERROR", o["name"], o["k"], o["shares_on"], o["error"][-2500:])
        out = [o for o in out if "error" not in o]
        if out and taste == "diagonal":
            summary(out)


def summary(out):
    from scipy import stats
    res = {}
    for name in sorted({o["name"] for o in out}):
        rows = [o for o in out if o["name"] == name and o["k"] >= 0]
        full = {o["shares_on"]: o for o in out if o["name"] == name and o["k"] < 0}
        A = {}                                                    # (resp, k) -> dict
        for o in rows:
            for i, r in enumerate(o["resp"]):
                e = A.setdefault((r, o["k"]), dict(shared=o["shared"][i]))
                if o["shares_on"]:
                    e["full"], e["hb"], e["hit_full"], e["hit_hb"] = o["lp_model"][i], o["lp_hb"][i], o["hit_model"][i], o["hit_hb"][i]
                else:
                    e["noshare"], e["hit_noshare"] = o["lp_model"][i], o["hit_model"][i]
        A = {key: e for key, e in A.items() if {"full", "hb", "noshare"} <= set(e)}

        def paired(a, b, subset=None):
            per = {}
            for (r, k), e in A.items():
                if subset is None or e["shared"] == subset:
                    per[r] = per.get(r, 0.0) + e[a] - e[b]
            v = np.array(list(per.values()))
            n = len(v)
            if n < 2:
                return dict(sum=float(v.sum()) if n else 0.0, ci=None, respondents=n, tasks=0)
            h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) * np.sqrt(n)
            return dict(sum=float(v.sum()), ci=[float(v.sum() - h), float(v.sum() + h)], respondents=n,
                        tasks=sum(1 for e in A.values() if subset is None or e["shared"] == subset))

        def gap(a, b):
            """(gain in shared tasks) - (gain in other tasks), per held-out task means, CI over respondents."""
            per = {}
            for (r, k), e in A.items():
                s = per.setdefault(r, [0.0, 0, 0.0, 0])
                i = 0 if e["shared"] else 2
                s[i] += e[a] - e[b]
                s[i + 1] += 1
            ns, no = sum(s[1] for s in per.values()), sum(s[3] for s in per.values())
            if ns == 0 or no == 0:
                return dict(per_task=None, ci=None, note="no held-out tasks on one side of the split")
            v = np.array([s[0] / ns * len(per) - s[2] / no * len(per) for s in per.values()])
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            return dict(per_task=float(v.mean()), ci=[float(v.mean() - h), float(v.mean() + h)])

        r = dict(heldout_tasks=len(A), shared_tasks=sum(e["shared"] for e in A.values()),
                 hit=dict(full=float(np.mean([e["hit_full"] for e in A.values()])),
                          noshare=float(np.mean([e["hit_noshare"] for e in A.values()])),
                          hb=float(np.mean([e["hit_hb"] for e in A.values()]))),
                 ll=dict(full=float(sum(e["full"] for e in A.values())), noshare=float(sum(e["noshare"] for e in A.values())),
                         hb=float(sum(e["hb"] for e in A.values()))))
        for a, b in (("full", "noshare"), ("full", "hb"), ("noshare", "hb")):
            r[f"{a}-{b}"] = dict(all=paired(a, b), shared=paired(a, b, True), other=paired(a, b, False), shared_minus_other=gap(a, b))
        if True in full and False in full:
            r["full_data"] = dict(lr=2 * (full[True]["ll"] - full[False]["ll"]),
                                  extra_params=full[True]["n_params"] - full[False]["n_params"],
                                  error_shares=full[True]["error_shares"], warnings=full[True]["warnings"])
        res[name] = r
    (HERE / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary(json.loads((HERE / "out.json").read_text()))
    elif sys.argv[1:] == ["tiny"]:
        out = []
        for name in ("camera", "electricity"):
            df, d = data(name)
            keep = df.resp.isin(sorted(df.resp.unique())[:40])
            js = df[keep].to_json(orient="split")
            for on in (True, False):
                out.append(one_fit(name, js, d.to_dict(), 0, on, tiny=True))
            out.append(one_fit(name, js, d.to_dict(), -1, True, tiny=True))
            out.append(one_fit(name, js, d.to_dict(), -1, False, tiny=True))
        summary(out)
