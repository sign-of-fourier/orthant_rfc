"""T42 add-on: engine order 2 (v0.3.1 "highest", default dup_corr) and order 2 with dup_corr = 0, same shelves and
references as t42 / divref."""
import json, sys, time
import numpy as np
import t42, orthant, divref_lib

def eng(mu, C, **kw):
    m, V = t42.diffs(mu, C)
    return np.asarray(orthant.cdf(np.zeros_like(m), V, mean=-m, **kw))

for J in map(int, sys.argv[1:]):
    r = json.load(open(f"{t42.OUT}/J{J}.json"))
    mu, C = t42.moments(t42.shelf[:J]); mu2, C2 = t42.moments(t42.shelf[1:J])
    ref = t42.norm(np.mean([t42.ghk(mu, C, 16384, s) for s in range(4)], 0))
    p, p2 = divref_lib.big(mu, C)
    dref = (p2 - np.delete(p, 0)) / p[0]
    for name, kw in (("engine_o2", dict(order=2)), ("engine_o2_nodup", dict(order=2, dup_corr=0))):
        t = time.time(); raw = eng(mu, C, **kw); sec = time.time() - t
        q, q2 = t42.norm(raw), t42.norm(eng(mu2, C2, **kw))
        dv = (q2 - np.delete(q, 0)) / q[0]
        d = dict(seconds=sec, raw_sum=float(raw.sum()), min_raw=float(raw.min()),
                 share_max_err_pts=float(100 * np.abs(q - ref).max()), share_mean_err_pts=float(100 * np.abs(q - ref).mean()),
                 drop_tv_exact=float(0.5 * np.abs(dv - dref).sum()))
        r["arms"][name] = d
        print(J, f"{name:16s} {sec:6.3f}s  share err max {d['share_max_err_pts']:.3f} mean {d['share_mean_err_pts']:.3f} pts"
                 f"  raw sum {d['raw_sum']:.3f}  min raw {d['min_raw']:.4f}  drop TV {d['drop_tv_exact']:.3f}", flush=True)
    json.dump(r, open(f"{t42.OUT}/J{J}.json", "w"), indent=1)
