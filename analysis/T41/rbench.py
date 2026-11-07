"""T41 capability benchmark on Modal CPU: R's probit fitters on rep 0 of the uneven truth (TEST.md).

    python rbench.py test            # 100 respondents, a few minutes: checks the scripts run
    python rbench.py full            # all 2,000 respondents, 6-hour limit each, both spawned together
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
LIMIT = 6 * 3600

image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("r-base-core", "r-base-dev", "gfortran", "liblapack-dev", "libblas-dev")
         .run_commands("Rscript -e 'install.packages(c(\"mlogit\", \"MNP\"), repos=\"https://cloud.r-project.org\", Ncpus=4)'",
                       "Rscript -e 'library(mlogit); library(MNP)'")
         .add_local_file(str(HERE / "rbench.R"), "/root/rbench.R"))
app = modal.App("orthant-rfc-t41-r", image=image)


@app.function(cpu=2.0, memory=6144, timeout=LIMIT + 900)
def bench(kind: str, csv_text: str, limit: int, n_draws: int = 10000) -> dict:
    Path("/tmp/r.csv").write_text(csv_text)
    t0 = time.time()
    try:
        p = subprocess.run(["Rscript", "/root/rbench.R", kind, "/tmp/r.csv", "/tmp/out", str(n_draws)],
                           capture_output=True, text=True, timeout=limit)
        status = "finished" if p.returncode == 0 else f"error (exit {p.returncode})"
        so, se = p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        status = f"stopped at the {limit / 3600:g}-hour limit"
        so = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        se = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
    coef = Path("/tmp/out_coef.csv")
    return dict(kind=kind, status=status, seconds=time.time() - t0, stdout=so[-20000:], stderr=se[-5000:],
                coef=coef.read_text() if coef.exists() else None)


def subset(csv, n):
    lines = csv.splitlines()
    keep = [lines[0]] + [l for l in lines[1:] if int(l.split(",", 1)[0]) <= n]
    return "\n".join(keep) + "\n"


if __name__ == "__main__":
    mode = sys.argv[1]
    csv = (OUT / "uneven_r0" / "responses.csv").read_text()
    if mode == "test":
        csv, limit, nd = subset(csv, int(sys.argv[3]) if len(sys.argv) > 3 else 100), 1200, 200
    else:
        limit, nd = LIMIT, 10000
    with modal.enable_output(), app.run():
        kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ("mlogit", "mnp")
        calls = {k: bench.spawn(k, csv, limit, nd) for k in kinds}
        for k, c in calls.items():
            r = c.get()
            (OUT / f"rbench_{mode}_{k}.json").write_text(json.dumps(r, indent=1))
            print(f"{k}: {r['status']} in {r['seconds'] / 60:.1f} min")
            print(r["stdout"][-1500:])
            print(r["stderr"][-800:])
