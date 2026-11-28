# T68: engine 0.3.5 vs batched OVUS and GHK: time and error per orthant, by dimension

Registered 2026-11-28 (requested by the user). A measurement, not a contest: it settles which method is faster
at which d, so the engine claims in conjoint `docs/MARKETING_STRATEGY.md` and ADVANTAGES.md can be stated.

## Why

The evidence on engine speed against batched OVUS conflicts. The engine was faster in T21 (3× at d = 21), T24
(95 vs 225 µs at d = 24) and T27 (1.5-2.1× to d = 32, equal at 64). A 2026-11-05 note (private engine notes,
no test) had batched OVUS 3-14× faster. Those runs used different builds, ports and settings, and all predate
engine 0.3.5 (2026-11-28), which made "high" / "highest" faster and added "surgical". 0.3.5 ships OVUS as its own
resolution, so both run in one build, on the same rows, in one process.

## Design

- Package: multivariate-probit 0.3.5 (the PyPI release's cp312 wheel), keyed. Methods: engine "low", "high",
  "highest", "surgical" (d ≤ 12 only; its documented range), "ovus"; GHK (NumPy, scrambled Sobol, variables in
  ascending-limit order) at M = 1,024 for context.
- MNP choice orthants: J = d + 1 alternatives, one choice per row, differenced against the chosen alternative, so
  P = Φ_d(upper; Σ) with upper = v_chosen − v_j and Σ = D Ω D'. Utilities v ~ N(0, 1).
- Two covariance kinds, a new Ω per row:
  - **random**: Ω = AA'/J + 0.5 I, A standard normal (T27's random Ω).
  - **grouped**: variance shares over three attributes (T15 style): Ω = 0.25 I + 0.40 F + 0.20 B + 0.15 K, where F,
    B, K are 1 when two alternatives share a flavor / brand / pack (4 / 4 / 2 levels, drawn at random).
- d = 6, 8, 12, 16, 24, 32, 48, 64. Rows: 1,000 at d ≤ 16, 300 above.
- Reference: the same GHK at M = 2^16 (2^15 at d ≥ 48), 8 independent scramblings; its standard error is reported,
  and a method's error is read only where it is above 3× the reference SE.
- Timing: one warm-up call, then 5 timed calls on all rows; median µs per row, with min and max. Threads: 1 (OMP,
  MKL, OpenBLAS set to 1) and 4, separate processes.
- Error: median |ΔP|, 90th percentile |Δ log P| against the reference.

## Readout (set before the run)

- Per (d, kind, threads): **engine faster** than OVUS if the engine's slowest of 5 calls beats OVUS's fastest;
  **OVUS faster** the other way round; otherwise **same**. Reported for "high" and "highest".
- Error ratios engine / OVUS and engine / GHK-1024 with the reference SE beside them.
- Claims about these two covariance kinds, these d and this machine only. Timings on the shared box vary (other
  services run there); the min-max spread is reported so that is visible.

## Cost

Local, $0, memory-capped (systemd-run MemoryMax=1400M). Reference GHK chunked to stay under the cap.
`t68.py`; results to `out/time_t<threads>.csv` and `out/summary.md`.

## Result (2026-11-28, local, $0; `out/time_t1.csv`, `out/time_t4.csv`, `out/summary.md`)

All 16 references built (median SE 1e-7 to 1.3e-6, below every method's error). Threads made no difference (1 and 4
within the min-max spread), so the figures below are 1 thread. µs per row, median |dP|; ratios OVUS / engine time.

**Speed, engine vs batched OVUS (same build, same rows), by the registered rule:**

| d | "high" | "highest" |
|---|---|---|
| 6-24 | OVUS faster (OVUS takes 0.31-0.86x the engine's time) | OVUS faster (0.07-0.20x) |
| 32 | same or OVUS faster (0.92-0.97x) | OVUS faster (0.22x) |
| 48-64 | **engine faster** (1.2-1.6x) | OVUS faster (0.27-0.39x) |

Both covariance kinds agree. So the 2026-11-05 note (OVUS 3-14x faster) matches "highest" (2.6-14x); T21, T24 and
T27 (engine faster) used older builds and do not hold on 0.3.5.

**Accuracy (median |dP|):**
- vs OVUS: "high" about equal at d = 6-8, better from d = 12; at d = 64 5.5e-5 vs 1.1e-3 (random). "highest" better
  at every d (4.8e-6 vs 1.1e-3 at d = 64). Tails (90th pct |d log P|): OVUS 0.12 at d = 6 rising to 4.1 at 64
  (random), 10 (grouped); "highest" 0.01-0.02 (random), 0.03-1.8 (grouped).
- **Failure:** on grouped Ω from d = 24, "high" returns P ≈ 0 on at least 10% of rows (90th pct |d log P| ~ 670);
  "highest" and "low" do not. Same failure kind as T21.
- vs GHK at 1,024 points: **GHK is more accurate than every engine setting** at d ≤ 32 in both kinds (random d = 16:
  GHK 1.0e-5 vs "highest" 6.6e-5; grouped d = 16: 2.6e-6 vs 1.4e-4), and about equal to "highest" at d = 48-64
  (random). GHK takes 4-16x "highest"'s time. GHK at matched accuracy (fewer points) was not timed, so T27's "GHK needs
  6-23x the engine's time at equal accuracy" is neither confirmed nor refuted here.
- "surgical" (d ≤ 12): median |dP| 1.1-2.6e-5 at 370-4,600 µs per row. GHK at 1,024 points is both faster (240-580
  µs) and more accurate (1.6-6.4e-6; tails 2e-4 to 9e-4 vs 1.6e-3 to 2e-2) at every d tested. The 2026-11-28 laptop
  note (surgical 3x faster than GHK at 3x lower error, d = 6) does not replicate on these rows; that note measured a
  fit's log-likelihood bias with a different GHK, so it is a different question, but on probability error there is
  no case for surgical over GHK here.

**Reading.** On 0.3.5, batched OVUS is the fastest method below d ≈ 32; the engine's "high" is faster than OVUS from
d = 48 and more accurate than OVUS from d = 12, but fails on grouped covariances from d = 24. GHK at 1,024 points is
the most accurate of all and 4-16x slower than "highest". Claims about these two covariance kinds, these d and this
box (shared; spreads in the table).

## Addendum (2026-11-28): two row designs, two uses; and the "P ≈ 0" rows

**Two designs, both valid.** The run above fixes the chosen alternative at 0 whatever the utilities. Since alternative
0 is no more or less likely than the rest, each row is the probability of an arbitrary alternative: the quantity a
market simulator computes for every product, unlikely ones included. A rerun draws the chosen alternative from the
model (choice = argmax(v + ε), ε ~ N(0, Ω)), so each row is the probability of an observed choice: the quantity a
likelihood fit computes. The two weight rows differently (median reference P at grouped d = 24: 0.0027 for any
alternative, 0.19 for observed choices), and each answers its own use. Neither replaces the other.

Rerun: `python t68.py ref|time|summary --drawn`; same d, rows, reference and timing rules; engine 0.3.5, 1 thread;
`out/drawn/time_t1.csv`, `out/drawn/summary.md`. Times are the same in both designs.

**Median |dP|, any alternative (simulator rows) / observed choice (fit rows):**

| d | kind | "high" | "highest" | OVUS | GHK 1,024 |
|---|---|---|---|---|---|
| 6 | random | 9.2e-4 / 1.8e-3 | 2.2e-4 / 3.4e-4 | 9.2e-4 / 1.2e-3 | 3.4e-6 / 8.6e-6 |
| 16 | random | 3.6e-4 / 1.1e-3 | 6.6e-5 / 2.1e-4 | 1.3e-3 / 2.3e-3 | 1.0e-5 / 2.9e-5 |
| 32 | random | 1.5e-4 / 5.5e-4 | 2.4e-5 / 9.5e-5 | 1.2e-3 / 2.3e-3 | 1.1e-5 / 5.7e-5 |
| 64 | random | 5.5e-5 / 2.5e-4 | 4.8e-6 / 3.9e-5 | 1.1e-3 / 2.6e-3 | 5.9e-6 / 7.6e-5 |
| 6 | grouped | 6.6e-4 / 1.9e-3 | 1.8e-4 / 3.7e-4 | 6.7e-4 / 8.3e-4 | 1.6e-6 / 5.2e-6 |
| 16 | grouped | 4.3e-4 / 3.3e-3 | 1.4e-4 / 7.5e-4 | 7.4e-4 / 1.7e-3 | 2.6e-6 / 2.8e-5 |
| 32 | grouped | 1.9e-4 / 3.4e-3 | 1.0e-4 / 8.4e-4 | 4.8e-4 / 2.0e-3 | 1.6e-6 / 4.8e-5 |
| 64 | grouped | 7.0e-5 / 3.6e-3 | 3.6e-5 / 1.1e-3 | 2.5e-4 / 1.9e-3 | 5.5e-7 / 8.9e-5 |

Reference SE is 1e-7 to 2e-5, below every entry.

- **Random Ω:** the engine is more accurate than OVUS in both uses from d = 12; at d = 64 "high" 20× (simulator
  rows) / 10× (fit rows) and "highest" 230× / 67×.
- **Grouped Ω: the uses disagree, and both hold.** On simulator rows "high" is about equal to OVUS at d = 6 and
  more accurate from d = 8 (1.2× at d = 8, up to 3.6× at d = 24 and 64); on fit rows it is less accurate than OVUS at every d (OVUS
  1.4-2.2× lower, 1-2e-3 absolute). "highest" beats OVUS in both: 4-8× on simulator rows, about 2× on fit rows.
  So the engine's grouped advantage is on unlikely alternatives; on likely ones OVUS is ahead of "high".
- **GHK 1,024** is the most accurate at d ≤ 32 in both uses and on grouped Ω at every d. On random Ω, "highest"
  ties it at d = 48-64 on simulator rows and beats it at d = 64 on fit rows (3.9e-5 vs 7.6e-5). GHK takes about
  4× "highest"'s time throughout.
- **"surgical"** (d = 6-12) loses to GHK-1024 on both time and error in both uses (fit rows: 1.7-8.4e-5 vs
  5-19e-6, at 1.5-8× GHK's time).
- The 2026-10-26 high-d comparison (order 2 20-70× tighter than OVUS on random Ω, ~2× on shared components) drew its
  choices; it agrees with the fit-row column.

**The "P ≈ 0" rows.** They are exact 0.0 returns (no negatives, no NaN) on simulator rows whose reference P is
about 1e-6, |dP| about 3e-6. They start at d = 16 (5.8% of rows; 10.7% at d = 24, 17% at d = 48), and "highest"
has them too (1-2%); the 90th percentile hid both. For a share that error is negligible. On fit rows they are rare
(weight ∝ P: 3e-5 to 3e-4 of the data; none in 4,600 drawn rows at d = 16-48, smallest P 6e-5), but a fit at a
bad trial parameter can make an observed choice tiny, and log 0 ends the fit. multivariate-probit **0.3.6**
recomputes any row the engine puts at or below 0 with OVUS: on the simulator rows above it returns no zeros, and
the grouped 90th-percentile |d log P| for "high" falls from ~680 to 0.6 (d = 16) - 5.4 (d = 48).
