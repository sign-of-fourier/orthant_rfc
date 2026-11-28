"""T39 first pass on Modal: PMVP fits (H100, M = 512) and HB-IL / HB-SCX fits (CPU). Each job regenerates its
dataset from the seed (t39.make_data), fits, and writes a pickle to the volume t39-results; finished jobs are
skipped on rerun. Local arms and scoring run afterwards on this box (python t39.py score).

    cd analysis/T39 && PYTHONPATH=~/projects/conjoint/src:. modal run modal_run.py
    modal volume get t39-results / out/fits
"""
import itertools

import modal

app = modal.App("t39-run")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
         .add_local_python_source("conjoint", "t39"))
vol = modal.Volume.from_name("t39-results", create_if_missing=True)
ROOT = "/vol"


def _name(arm, kind, k, N, rep):
    return f"{arm}_{kind}_{k}_{N}_{rep}.pkl"


def _done(name):
    import os
    vol.reload()
    return os.path.exists(f"{ROOT}/{name}")


def _save(name, obj):
    import pickle
    with open(f"{ROOT}/{name}", "wb") as f:
        pickle.dump(obj, f)
    vol.commit()


@app.function(image=image, gpu="H100", timeout=3600, max_containers=2, volumes={ROOT: vol})
def pmvp_fn(kind, k, N, rep):
    import t39
    name = _name("PMVP", kind, k, N, rep)
    if _done(name):
        return name, "cached"
    logp, Y = t39.make_data(kind, k, N, rep)
    res = t39.pmvp_job_local(logp, Y, k, se=(kind == "H3" and k <= 12), device="cuda")
    _save(name, res)
    return name, f"{res['seconds']:.0f} s, {res['rounds']} rounds, converged {res['converged']}"


@app.function(image=image, cpu=2, memory=4096, timeout=3600, max_containers=40, volumes={ROOT: vol})
def hb_fn(kind, k, N, rep, cross):
    import torch

    import t39
    torch.set_num_threads(2)
    name = _name("HB-SCX" if cross else "HB-IL", kind, k, N, rep)
    if _done(name):
        return name, "cached"
    logp, Y = t39.make_data(kind, k, N, rep)
    res = t39.hb_job_local(logp, Y, cross)
    _save(name, res)
    return name, f"{res['seconds']:.0f} s, accept {res['accept']:.2f}"


@app.local_entrypoint()
def main(only: str = ""):
    import t39
    cells = list(itertools.product(t39.TRUTHS, t39.KS, t39.NS, t39.REPS))
    calls = []
    if only in ("", "pmvp"):
        # biggest first so the two H100 containers stay busy to the end
        for c in sorted(cells, key=lambda c: (-c[1], -c[2])):
            calls.append(pmvp_fn.spawn(*c))
    if only in ("", "hb"):
        for c in cells:
            for cross in (False, True):
                calls.append(hb_fn.spawn(*c, cross))
    print(f"spawned {len(calls)} jobs", flush=True)
    for i, fc in enumerate(calls):
        try:
            name, msg = fc.get()
            print(f"[{i + 1}/{len(calls)}] {name}: {msg}", flush=True)
        except Exception as e:                                             # noqa: BLE001
            print(f"[{i + 1}/{len(calls)}] ERROR {type(e).__name__}: {str(e)[:300]}", flush=True)
