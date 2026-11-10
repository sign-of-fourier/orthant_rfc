"""Per-task CPU fit vs the GPU panel fit vs the truth, on the showcase: shelf shares, diversion when each product is
dropped, the launch (Volt Berry 500ml added: share of its sales from Volt Berry 250ml)."""
import copy
import json
import sys
from pathlib import Path

import numpy as np

from conjoint.cbc.simulator import Simulator  # noqa: E402

HERE = Path(__file__).parent
TRUTH = json.loads((HERE / "inputs" / "truth.json").read_text())
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
pt = json.loads((HERE / f"fit_N{N}.json").read_text())
res = json.loads((HERE / "inputs" / "gpu_result.json").read_text())
res_pt = copy.deepcopy(res)
res_pt["params"]["theta"]["est"] = pt["theta"]
V = np.diag(np.array(pt["se"]) ** 2)                    # SEs only, for ranges in a quick check
res_pt["params"]["theta"]["cov"] = V.tolist()
gpu, cpu = Simulator(res, truth=TRUTH), Simulator(res_pt, truth=TRUTH)
shelf = gpu.design.meta["shelf"]
scen = gpu.design.meta["scenarios"][1]["products"]


def shares(sim, prods):
    a = sim.all_shares(prods, ("model", "truth"))
    return a["model"][0], a["truth"][0]


out = {}
g, t = shares(gpu, shelf)
c, _ = shares(cpu, shelf)
out["shelf_mae_pts"] = dict(gpu=float(100 * np.abs(g - t).mean()), cpu=float(100 * np.abs(c - t).mean()),
                            cpu_vs_gpu=float(100 * np.abs(c - g).mean()))
dg, dc, dt = [], [], []
for i in range(len(shelf)):
    rg = gpu.remove(shelf, i, ("model", "truth"))["models"]
    rc = cpu.remove(shelf, i, ("model",))["models"]
    dg.append([x["est"] for x in rg["model"]["diversion"]])
    dt.append([x["est"] for x in rg["truth"]["diversion"]])
    dc.append([x["est"] for x in rc["model"]["diversion"]])
dg, dc, dt = map(np.array, (dg, dc, dt))
out["diversion_tv_pts"] = dict(gpu=float(50 * np.abs(dg - dt).sum(1).mean() * 100 / 100 * 1),
                               cpu=float(50 * np.abs(dc - dt).sum(1).mean()),
                               cpu_vs_gpu=float(50 * np.abs(dc - dg).sum(1).mean()))
out["diversion_tv_pts"]["gpu"] = float(50 * np.abs(dg - dt).sum(1).mean())
li = len(scen) - 1
src = [j for j, p in enumerate(scen) if (p["brand"], p["flavor"], p["pack"]) == ("Volt", "Berry", "250ml can")][0]
for name, sim in (("gpu", gpu), ("cpu", cpu)):
    r = sim.remove(scen, li, ("model", "truth"))["models"]
    out[f"launch_from_volt_berry_250_{name}"] = r["model"]["diversion"][src]
    out["launch_from_volt_berry_250_truth"] = r["truth"]["diversion"][src]["est"]
out["fit"] = {k: pt[k] for k in ("N", "eval_s", "fit_s", "se_s", "n_iter", "n_eval")}
th, thg = np.array(pt["theta"]), np.array(pt["gpu_theta"])
se, seg = np.array(pt["se"]), np.array(pt["gpu_se"])
out["theta"] = [dict(name=n, cpu=round(a, 3), gpu=round(b, 3), cpu_se=round(s, 3), gpu_se=round(sg, 3))
                for n, a, b, s, sg in zip(pt["names"], th, thg, se, seg)]
(HERE / f"compare_N{N}.json").write_text(json.dumps(out, indent=1))
RESULT = out
print(json.dumps({k: v for k, v in out.items() if k != "theta"}, indent=1))
for r in out["theta"]:
    print(r)
