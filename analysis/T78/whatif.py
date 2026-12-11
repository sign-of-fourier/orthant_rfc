"""T78 blog numbers (2026-12-09): next-choice table and what-if recounts with one candidate removed.
Ballot rules as replay.py (overvote ends the ballot). Recount: drop the candidate from every ballot, then eliminate the
last-place candidate each round until two remain. Checked by reproducing the certified final rounds unchanged."""
import sys, collections, pandas as pd
from replay import clean

def load(year):
    p = "data/mayor2025.csv.gz" if year == 2025 else "data/2021/mayor2021.csv.gz"
    d = pd.read_csv(p, dtype=str).fillna("undervote")
    return [b for b in (clean(list(r), "exhaust") for r in d[["r1","r2","r3","r4","r5"]].itertuples(index=False)) if b]

def rcv(B, drop=None):
    B = [[c for c in b if c != drop] for b in B]
    active = {c for b in B for c in b}
    while True:
        t = collections.Counter(next((c for c in b if c in active), "inactive") for b in B)
        live = {c: t[c] for c in active}
        if len(live) <= 2:
            return live, t["inactive"]
        active.remove(min(live, key=live.get))

def nxt(B, x):
    t = collections.Counter((b[1] if len(b) > 1 else "no one") for b in B if b[0] == x)
    n = sum(t.values())
    return n, [(c, 100 * v / n) for c, v in t.most_common(5)]

if __name__ == "__main__":
  for year, finals in ((2025, ["Zohran Kwame Mamdani", "Andrew M. Cuomo", "Brad Lander"]),
                       (2021, ["Eric L. Adams", "Kathryn A. Garcia", "Maya D. Wiley"])):
      B = load(year)
      first = collections.Counter(b[0] for b in B); tot = sum(first.values())
      print(f"== {year}: {len(B)} valid ballots")
      for c, v in first.most_common(5):
          n, top = nxt(B, c)
          print(f"  {c:22s} first {100*v/tot:5.1f}%  next: " + ", ".join(f"{k} {p:.0f}%" for k, p in top))
      for drop in [None] + finals:
          live, inact = rcv(B, drop)
          s = sum(live.values())
          print(f"  without {drop or '(nobody: actual)'}: " + ", ".join(f"{c} {v} ({100*v/s:.1f}%)" for c, v in sorted(live.items(), key=lambda kv: -kv[1])) + f"; inactive {inact}")

