"""T78 data prep: the NYC Board of Elections cast vote record -> one row per ballot with the DEM mayoral rankings by
candidate name.

    python prep.py            # June 24, 2025 primary: data/cvr2025.zip (2025_Primary_CVR_2025-07-17.zip)
    python prep.py 2021       # June 22, 2021 primary: data/2021/cvr2021.zip (PE2021_CVR_Final.zip)

Output: data/mayor2025.csv.gz or data/2021/mayor2021.csv.gz with
file, cvr (the record id), precinct ("AD: 68 ED: 028"), r1..r5 (candidate name, "undervote", "overvote" or
"Write-in"). Ballots with no mayoral ranking at all (the contest not on them, or left blank) are dropped and counted.

Streams each workbook (read-only) so the 4 GB box copes; run with nice under a memory cap.
"""
from __future__ import annotations

import csv
import gzip
import sys
import zipfile
from pathlib import Path

import openpyxl

D = Path(__file__).parent / "data"


def names(z):
    lk = next(n for n in z.namelist() if n.endswith("CandidacyID_To_Name.xlsx"))
    with z.open(lk) as f:
        ws = openpyxl.load_workbook(f, read_only=True).worksheets[0]
        ws.reset_dimensions()
        return {str(a): str(b) for a, b in ws.iter_rows(min_row=2, values_only=True) if a is not None}


def main():
    year = sys.argv[1] if len(sys.argv) > 1 else "2025"
    d = D if year == "2025" else D / year
    z = zipfile.ZipFile(d / f"cvr{year}.zip")
    lookup = names(z)
    files = sorted(n for n in z.namelist() if n.rsplit("/", 1)[-1].startswith(f"{year}P") and n.endswith(".xlsx")
                   and "CandidacyID" not in n and "/hashfiles/" not in n)
    kept = dropped = 0
    with gzip.open(d / f"mayor{year}.csv.gz", "wt", newline="") as out:
        w = csv.writer(out)
        w.writerow(["file", "cvr", "precinct", "r1", "r2", "r3", "r4", "r5"])
        for name in files:
            with z.open(name) as f:
                ws = openpyxl.load_workbook(f, read_only=True).worksheets[0]
                ws.reset_dimensions()
                it = ws.iter_rows(values_only=True)
                head = next(it)
                cols = [i for i, c in enumerate(head) if c and str(c).startswith("DEM Mayor Choice")]
                if len(cols) != 5:
                    print(f"{name}: {len(cols)} mayor columns, skipped", flush=True)
                    continue
                pcol = head.index("Precinct")
                k0 = kept
                for row in it:
                    r = [row[i] for i in cols]
                    if all(v is None or v == "undervote" for v in r):
                        dropped += 1
                        continue
                    r = [lookup.get(str(v), str(v)) if v is not None else "undervote" for v in r]
                    w.writerow([name.rsplit("/", 1)[-1][:-5], row[0], row[pcol], *r])
                    kept += 1
            print(f"{name}: {kept - k0} ballots", flush=True)
    print(f"done: {kept} ballots with a mayoral ranking, {dropped} without", flush=True)


if __name__ == "__main__":
    sys.exit(main())
