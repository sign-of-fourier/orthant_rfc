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
