"""T78 probe (2026-12-09): one plausibility fit on one H100 to measure time. 2,000 training ballots, Mamdani dropped,
blind dropout (2026-12-09 RFC wiring check), HB logit at the platform's 20,000 iterations. Hard timeout 600 s: at most ~$0.80 (H100
$4.60/h + container start). run()'s deadline (timeout - 180 s) cuts refinement steps rather than losing the fit.

    cd analysis/T78 && MODAL_PROFILE=markshipman4273 PYTHONPATH=~/projects/conjoint/src modal run probe.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
TIMEOUT = 600
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3", "scikit-learn==1.7.0")
         .add_local_python_source("conjoint")
         .add_local_file(HERE / "plaus.py", "/root/plaus.py")
         .add_local_file(HERE / "data" / "mayor2025.csv.gz", "/root/mayor2025.csv.gz"))
app = modal.App("t78-probe", image=image)


@app.function(gpu="H100", timeout=TIMEOUT)
def probe(n_train=5000):
    import sys
    sys.path.insert(0, "/root")
    import plaus
    t0 = time.time()
    job = dict(path="/root/mayor2025.csv.gz", seed=0, n_train=n_train, n_test=100000, x=plaus.DROP[0], cut=True,
               hb_iters=20000, gpu=True, log=True)
    r = plaus.one(job)
    r["total_s"] = round(time.time() - t0, 1)
    return r


@app.local_entrypoint()
def main():
    r = probe.remote()
    (HERE / "probe_out.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r["info"]), "total", r["total_s"])
    print({m: (round(100 * e["mae"], 2), round(100 * e["cand"], 2)) for m, e in r["errors"].items()}, "full, among candidates")
    print(r["info"]["rfc"])
