"""T78 check, 2021: replay the official ranked-choice count of the June 22, 2021 DEM mayoral primary from
data/2021/mayor2021.csv.gz and compare every round with the BOE's certified statement (data/2021/official_rounds.pdf,
July 20, 2021). Ballot rules as replay.py (2025): undervotes skipped, a repeated candidate counts once, an overvote
ends the ballot.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from replay import clean

ADAMS, WILEY, GARCIA, YANG = "Eric L. Adams", "Maya D. Wiley", "Kathryn A. Garcia", "Andrew Yang"
STRINGER, MORALES, MCGUIRE, DONOVAN = "Scott M. Stringer", "Dianne Morales", "Raymond J. McGuire", "Shaun Donovan"
FOLDENAUER, CHANG, PRINCE, TAYLOR, WRIGHT = ("Aaron S. Foldenauer", "Art Chang", "Paperboy Love Prince",
                                             "Joycelyn Taylor", "Isaac Wright Jr.")
ALL = [ADAMS, WILEY, GARCIA, YANG, STRINGER, MORALES, MCGUIRE, DONOVAN, FOLDENAUER, CHANG, PRINCE, TAYLOR, WRIGHT,
       "Write-in"]
OUT = [["Write-in"], [WRIGHT], [PRINCE, FOLDENAUER, CHANG, TAYLOR], [DONOVAN], [MCGUIRE, MORALES, STRINGER], [YANG],
       [WILEY]]                                       # eliminated after rounds 1..7
OFFICIAL = {  # votes per round from the certified statement (inactive is cumulative)
    1: {ADAMS: 289403, WILEY: 201127, GARCIA: 184463, YANG: 115130, STRINGER: 51778, MORALES: 26495, MCGUIRE: 25242,
        DONOVAN: 23167, FOLDENAUER: 7742, CHANG: 7048, PRINCE: 3964, TAYLOR: 2662, WRIGHT: 2242, "Write-in": 1568},
    2: {ADAMS: 289603, WILEY: 201193, GARCIA: 184571, YANG: 115301, STRINGER: 51850, MORALES: 26534, MCGUIRE: 25272,
        DONOVAN: 23189, FOLDENAUER: 7758, CHANG: 7064, PRINCE: 4007, TAYLOR: 2683, WRIGHT: 2254, "inactive": 752},
    3: {ADAMS: 290055, WILEY: 201518, GARCIA: 184669, YANG: 115502, STRINGER: 51951, MORALES: 26645, MCGUIRE: 25418,
        DONOVAN: 23314, FOLDENAUER: 7819, CHANG: 7093, PRINCE: 4060, TAYLOR: 2780, "inactive": 1207},
    4: {ADAMS: 291806, WILEY: 206013, GARCIA: 186731, YANG: 118008, STRINGER: 53599, MORALES: 30157, MCGUIRE: 26361,
        DONOVAN: 24042, "inactive": 5314},
    5: {ADAMS: 295798, WILEY: 209108, GARCIA: 191876, YANG: 121597, STRINGER: 56723, MORALES: 30933, MCGUIRE: 27934,
        "inactive": 8062},
    6: {ADAMS: 317092, WILEY: 239174, GARCIA: 223634, YANG: 135686, "inactive": 26445},
    7: {ADAMS: 354657, WILEY: 254728, GARCIA: 266932, "inactive": 65714},
    8: {ADAMS: 404513, GARCIA: 397316, "inactive": 140202},
}


def main():
    d = pd.read_csv(Path(__file__).parent / "data/2021/mayor2021.csv.gz", dtype=str)
    B = [clean(r, "exhaust") for r in d[["r1", "r2", "r3", "r4", "r5"]].to_numpy()]
    active, base = set(ALL), None
    worst = 0
    for rnd in range(1, 9):
        tally = {}
        for b in B:
            top = next((c for c in b if c in active), "inactive")
            tally[top] = tally.get(top, 0) + 1
        if rnd == 1:
            base = tally.get("inactive", 0)          # never valid in round 1: not counted officially
        tally["inactive"] = tally.get("inactive", 0) - base
        diffs = {c: tally.get(c, 0) - v for c, v in OFFICIAL[rnd].items()}
        worst = max(worst, max(abs(v) for v in diffs.values()))
        print(f"round {rnd}: " + ", ".join(f"{c.split()[-1] if c != 'inactive' else c} {v:+d}" for c, v in diffs.items()))
        if rnd <= 7:
            active -= set(OUT[rnd - 1])
    print(f"ballots with a ranking {len(d)}; never valid in round 1 {base}; largest difference from the certified "
          f"count {worst}")


if __name__ == "__main__":
    main()
