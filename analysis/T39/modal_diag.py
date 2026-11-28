"""T39 diagnostic: PMVP at k = 30 with a larger taste-covariance rank (8, full) vs rank 2 at higher M.

    cd analysis/T39 && PYTHONPATH=~/projects/conjoint/src:. modal run modal_diag.py
    modal volume get --force t39-results /diag out/fits
"""
import modal

app = modal.App("t39-diag")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "numpy==2.4.6", "scipy==1.18.1", "pandas==2.3.3")
         .add_local_python_source("conjoint", "t39"))
vol = modal.Volume.from_name("t39-results")
ROOT = "/vol"


def _done(name):
    import os
    vol.reload()
    return os.path.exists(f"{ROOT}/{name}")


def _save(name, obj):
    import pickle
    with open(f"{ROOT}/{name}", "wb") as f:
        pickle.dump(obj, f)
    vol.commit()
JOBS = [("H1", 0, 8, 512), ("H1", 1, 8, 512), ("H3", 0, 8, 512),
        ("H1", 0, None, 512), ("H1", 1, None, 512), ("H3", 0, None, 512),
        ("H1", 0, 2, 2048)]


@app.function(image=image, gpu="H100", timeout=3600, max_containers=4, volumes={ROOT: vol})
def diag_fn(kind, rep, rank, M):
    import os

    import t39
    os.makedirs(f"{ROOT}/diag", exist_ok=True)
    name = f"diag/PMVP-r{rank or 'full'}-M{M}_{kind}_30_1000_{rep}.pkl"
    if _done(name):
        return name, "cached"
    logp, Y = t39.make_data(kind, 30, 1000, rep)
    res = t39.pmvp_job_local(logp, Y, 30, device="cuda", M=M, rank=rank)
    _save(name, res)
    return name, f"{res['seconds']:.0f} s, {res['rounds']} rounds, ll {res['ll']:.1f}, converged {res['converged']}"


@app.local_entrypoint()
def main():
    calls = [diag_fn.spawn(*j) for j in JOBS]
    for fc in calls:
        try:
            print(*fc.get(), flush=True)
        except Exception as e:                                             # noqa: BLE001
            print("ERROR", type(e).__name__, str(e)[:300], flush=True)
