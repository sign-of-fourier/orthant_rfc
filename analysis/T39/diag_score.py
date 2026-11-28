"""Score the k = 30 diagnostic PMVP fits (out/fits/diag) against the first-pass PMVP and incumbents."""
import json
import pickle
import sys
from pathlib import Path

import t39

rows = []
for f in sorted(Path("out/fits/diag").glob("*.pkl")):
    arm, kind, k, N, rep = f.stem.split("_")
    res = pickle.load(open(f, "rb"))
    sc = t39.score_dataset(kind, 30, 1000, int(rep), {"PMVP": res})["PMVP"]
    base = json.loads((t39.OUT / "scores" / f"{kind}_30_1000_{rep}.json").read_text())
    rows.append((kind, rep, arm, res["ll"], res["seconds"], sc))
    for ref in ("PMVP", "IFM", "HB-IL") if arm.endswith("M512") and "r8" in arm else ():
        rows.append((kind, rep, f"{ref} (first pass)", float("nan"), float("nan"), base[ref]))
keys = ("marg_mae_pts", "joint2_mae_pts", "xjoint_mae_pts", "taste_share", "taste_share_true")
print("| truth | rep | arm | LL | sec | " + " | ".join(keys) + " |")
for kind, rep, arm, ll, sec, sc in sorted(rows, key=lambda r: (r[0], r[1])):
    print(f"| {kind} | {rep} | {arm} | {ll:.1f} | {sec:.0f} | " + " | ".join(f"{sc.get(x, float('nan')):.3f}" for x in keys) + " |")
sys.stdout.flush()
