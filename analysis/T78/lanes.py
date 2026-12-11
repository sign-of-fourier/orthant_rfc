"""T78 blog: next-choice matrix (share of each candidate's first-choice voters, % of all incl. no one)."""
import collections
from whatif import load
for year, C in ((2025, ["Zohran Kwame Mamdani", "Andrew M. Cuomo", "Brad Lander", "Adrienne E. Adams"]),
                (2021, ["Eric L. Adams", "Maya D. Wiley", "Kathryn A. Garcia", "Andrew Yang"])):
    B = load(year); print("==", year)
    for x in C:
        t = collections.Counter((b[1] if len(b) > 1 else "no one") for b in B if b[0] == x); n = sum(t.values())
        row = [100 * t[c] / n for c in C] + [100 * (n - sum(t[c] for c in C) - t["no one"]) / n, 100 * t["no one"] / n]
        print(f"  {x:22s} " + " ".join(f"{v:5.1f}" for v in row))
