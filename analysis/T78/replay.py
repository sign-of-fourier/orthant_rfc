"""T78 check: replay the official ranked-choice count from data/mayor2025.csv.gz and compare with the BOE's certified
rounds (data/official_rounds.pdf, July 22, 2025).

Ballot rules tried: an undervote at a rank is skipped; a candidate ranked twice counts once; an overvote either ends
the ballot (overvote="exhaust") or is skipped like an undervote (overvote="skip"). The count follows the official
rounds: round 1 first valid choices; round 2 write-ins out; round 3 every candidate but the top two out.
"""
from __future__ import annotations

import pandas as pd

OFFICIAL = {  # round 1 and round 3 (final), from the certified statement
    1: {"Zohran Kwame Mamdani": 469642, "Andrew M. Cuomo": 387137, "Brad Lander": 120634, "Adrienne E. Adams": 44192,
        "Scott M. Stringer": 17820, "Zellnor Myrie": 10593, "Whitney R. Tilson": 8443, "Michael Blake": 4366,
        "Jessica Ramos": 4273, "Paperboy Love Prince": 1560, "Selma K. Bartholomew": 1489, "Write-in": 1581},
    3: {"Zohran Kwame Mamdani": 573169, "Andrew M. Cuomo": 443229, "inactive": 55332},
}


def clean(row, overvote):
    out = []
    for v in row:
        if v == "undervote":
            continue
        if v == "overvote":
            if overvote == "exhaust":
                break
            continue
        if v not in out:
            out.append(v)
    return out


def count(ballots, active):
    tally = {}
    for b in ballots:
        top = next((c for c in b if c in active), "inactive")
        tally[top] = tally.get(top, 0) + 1
    return tally


def main():
    d = pd.read_csv(__file__.replace("replay.py", "data/mayor2025.csv.gz"), dtype=str)
    R = d[["r1", "r2", "r3", "r4", "r5"]].to_numpy()
    for rule in ("exhaust", "skip"):
        B = [clean(r, rule) for r in R]
        cands = set(OFFICIAL[1])
        r1 = count(B, cands)
        r3 = count(B, {"Zohran Kwame Mamdani", "Andrew M. Cuomo"})
        print(f"overvote = {rule}")
        for c, v in OFFICIAL[1].items():
            print(f"  R1 {c:24s} file {r1.get(c, 0):7d}  official {v:7d}  diff {r1.get(c, 0) - v:+6d}")
        for c, v in OFFICIAL[3].items():
            print(f"  R3 {c:24s} file {r3.get(c, 0):7d}  official {v:7d}  diff {r3.get(c, 0) - v:+6d}")


if __name__ == "__main__":
    main()
