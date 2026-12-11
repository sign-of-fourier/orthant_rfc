"""T78 main run (2026-12-09): training sizes 500 / 2,000 / 5,000 x 4 dropped candidates x {holdout, blind} x 5
splits = 120 fits, one H100 each, 100,000 test ballots per split; models: probit, HB logit (share of preference,
first choice, RFC tuned and oracle), plain logit. Measured: 2,000 ~65 s, 5,000 ~105 s per fit. Per-fit timeouts
150 / 180 / 300 s; at most 8 containers; a local `timeout 2880` (48 min) caps the run: at most 8 x 0.8 h x $4.60 =
$29.40; expected ~$15. Results are appended to main.jsonl as they finish. (The plausibility run, 2,000 x 3 splits:
out.json, from the earlier version of this file.)

    cd analysis/T78 && MODAL_PROFILE=markshipman4273 PYTHONPATH=~/projects/conjoint/src timeout 2880 modal run t78.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
TIMEOUTS = {500: 150, 2000: 180, 5000: 300}
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3", "scikit-learn==1.7.0")
         .add_local_python_source("conjoint")
         .add_local_file(HERE / "plaus.py", "/root/plaus.py")
         .add_local_file(HERE / "data" / "mayor2025.csv.gz", "/root/mayor2025.csv.gz"))
app = modal.App("t78", image=image)
DROP = ["Zohran Kwame Mamdani", "Andrew M. Cuomo", "Brad Lander", "Adrienne E. Adams"]


def _fit(job):
    import sys
    sys.path.insert(0, "/root")
    import plaus
    t0 = time.time()
    job = dict(job, path="/root/mayor2025.csv.gz", n_test=100000, hb_iters=20000, gpu=True,
               deadline=None)
    r = plaus.one(job)
    r["total_s"] = round(time.time() - t0, 1)
    return r


@app.function(gpu="H100", timeout=TIMEOUTS[500], max_containers=8)
def fit_500(job):
    return _fit(job)


@app.function(gpu="H100", timeout=TIMEOUTS[2000], max_containers=8)
def fit_2000(job):
    return _fit(job)


@app.function(gpu="H100", timeout=TIMEOUTS[5000], max_containers=8)
def fit_5000(job):
    return _fit(job)


fits = {500: fit_500, 2000: fit_2000, 5000: fit_5000}


@app.local_entrypoint()
def main():
    n_ok = 0
    with open(HERE / "main.jsonl", "a") as f:
        for n in TIMEOUTS:
            jobs = [dict(seed=s, n_train=n, x=x, cut=cut) for s in range(1, 6) for x in DROP for cut in (False, True)]
            for r in fits[n].map(jobs, return_exceptions=True):
                if isinstance(r, Exception):
                    print(n, "failed:", repr(r)[:200], flush=True)
                    continue
                f.write(json.dumps(r) + "\n")
                f.flush()
                n_ok += 1
                j = r["job"]
                print(n, j["x"].split()[-1], "blind" if j["cut"] else "holdout", j["seed"], r["total_s"],
                      {m: round(100 * e["cand"], 2) for m, e in r["errors"].items()}, flush=True)
    print(f"{n_ok} of {3 * 40} fits")
