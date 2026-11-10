"""Showcase data (same seed as the site), respondent subsamples for Step 1."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from conjoint.cbc.simulate import make_showcase
base = Path("data/full")
if not (base / "responses.csv").exists():
    make_showcase(base)
df = pd.read_csv(base / "responses.csv")
for N in map(int, sys.argv[1].split(",")):
    for rep in range(int(sys.argv[2])):
        out = Path(f"data/n{N}_r{rep}"); out.mkdir(parents=True, exist_ok=True)
        ids = np.random.default_rng(1000 * N + rep).choice(df.resp.unique(), N, replace=False)
        df[df.resp.isin(ids)].to_csv(out / "responses.csv", index=False)
        (out / "design.json").write_text((base / "design.json").read_text())
        (out / "truth.json").write_text((base / "truth.json").read_text())
