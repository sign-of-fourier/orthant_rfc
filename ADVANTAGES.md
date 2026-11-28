# Where the advantage is

**Stale (2026-11-10): not maintained.** Last real update 2026-10-27 (through T37). Current claims and their
status: [FEATURES.md](FEATURES.md); business cases: [USE_CASES.md](USE_CASES.md); per-test results: PLAN.md and
`analysis/T<n>/TEST.md`; the product's claims, comparison chart and tech list: conjoint `docs/MARKETING_STRATEGY.md`.
Kept for history; check a number against its TEST.md before using it.

**Correction (2026-11-28): engine speed vs OVUS.** The engine-vs-OVUS speed rows below (screening 3.6-20×, likelihood
1.5-2.1×, scoring 5-6×) were timed against per-row OVUS. Against batched OVUS the evidence is mixed: the engine was
faster in T21, T24 and T27 (to d = 32), and an untested 2026-11-05 benchmark had OVUS 3-14× faster; all predate
engine 0.3.5. T68 (0.3.5, same rows): batched OVUS is faster than "high" to d ≈ 32, "high" faster from d = 48
(1.2-1.6x), "highest" slower at every d. Accuracy, two uses (T68 + addendum): on random Ω the engine is more
accurate than OVUS from d = 12 for both P of any alternative (simulator; d = 64: 20x "high", 230x "highest") and P
of observed choices (fit; 10x, 67x). On grouped Ω "high" is ahead of OVUS for simulator rows (to 3.6x) and behind it
for fit rows (1.4-2.2x); "highest" is ahead for both (4-8x, ~2x). GHK at 1,024 points is more accurate than every engine setting to
d = 32. T27's equal-accuracy speed vs GHK was not rechecked.
As a search screen a shared-draw simulator beat the engine (T26); the platform's fits use GHK (T18, T46). Current
map: conjoint `docs/MARKETING_STRATEGY.md` "Orthant engine: where it is the best choice".

Last updated 2026-10-27 (through T37; SP / RP scope added; engine vs OVUS at d = 32–256; MBC switch point). Maintained alongside [PLAN.md](PLAN.md); each test's full write-up is in
`analysis/T<n>/TEST.md`. The business use cases this supports, and which survive the incumbents' workarounds, are
in [USE_CASES.md](USE_CASES.md).

The project is about scale: unlocking problems that are too big or too slow for the incumbents, (1) with the
engine and (2) with the GPU. This page lists only the cases where we have an advantage. Speed claims are against
the right incumbent: the GPU probit pipeline against HB-MNL + RFC (logit IIA), the engine against OVUS (the other
analytic orthant approximation). Errors are absolute (probability or share points); decisions are compared in
regret points or flipped decisions against a known truth.

**Enabled** means the technique was impractical before (too slow, too costly, or impossible for the incumbent's
method) and is now practical, and it beats the incumbent at something.

**Source** says what the advantage comes from:

- **Model**: the probit model itself (MVP for pick-any, MNP for single choice), whose correlated errors represent
  near-duplicates and linked items that logit IIA and coded subsets cannot.
- **GPU**: the probit fit on a GPU (GHK likelihood in torch on Modal), which makes a slow fit practical.
- **Engine**: the analytic orthant approximation, used for scoring and screening decisions, and (exploratory, T27)
  as the likelihood of a cross-sectional MNP fit. Panel likelihoods with respondent random effects stay with GHK.

**Incumbent readout.** Unless a row says otherwise, the HB-MNL incumbent is simulated on respondent point estimates
(posterior means), which is Sawtooth's and Conjointly's documented practice (Sawtooth recommends RFC; Orme 2020
recommends point estimates over draws). Simulating HB-MNL over its posterior draws is an option Sawtooth documents.
At J = 60 it closed the share and decision gaps against MNP (T31); on T15's assortment decision it did not (T34:
1.74 of the 1.85-point gap remains); on T20's small CBC it about halved the floor without removing it (T35).

**Focus: stated preference.** This page focuses on stated-preference (SP) conjoint, designed CBC and MBC surveys,
judged against SP tools (Sawtooth, Conjointly), because that is where the product fits. Revealed preference (RP:
scanner baskets, loyalty panels, click data) is not the fit, so it is not the focus; it is not forgotten. Early on
the only real data at hand was RP, and those results stand as results, tagged **[RP]** where they appear and
collected under [Revealed-preference results](#revealed-preference-results-not-the-focus) below. They don't carry
over to SP claims on their own (a win on RP baskets doesn't show a CBC captures the effect), so each SP claim
still needs SP evidence. The only real SP dataset tested is Swissmetro (T22). An SP + RP fusion study would be a
separate, labelled case.

## At a glance

| problem | source | incumbent: time / error | ours: time / error | enabled | beats the incumbent at |
|---|---|---|---|---|---|
| **MBC beyond the coded-subset cap**, k = 6–30 linked items | Model | coded subsets: combinations grow as 2^k, capped near k = 5. Flips 146 of 240 decisions at k = 6–12 (T2), 207 of 240 at k = 20–30 (T14) | MVP by IFM, CPU, seconds. Flips 28 of 240 (T2), 50 of 240 (T14) | **yes** | decisions: 118–157 fewer flips of 240 (sim); real holdouts back MVP 4–0 (T3, 8 items) and 3–0 (T14, 24 items) [RP]; real takeaway baskets [RP], 21 groups vs coded subsets over all of them: +0.11 to +0.36 nats per order, top-10 bundles 0.16–1.31 pts closer (T21). **Vs Sawtooth's recommended large-menu model (serial cross-effects): tie**, 49 vs 50 flips of 240 (T33); all-pairs cross-effects tied on real baskets (T19) [RP] |
| **Shelf CBC, multinomial probit**, J = 20, N = 1,000, 12 tasks | Model + GPU; engine screens the decision search | HB-MNL + RFC-S (point estimates), CPU: 3–4 min | MNP before T18: 4.5 h (L4), 19–27 min (H100). After T18: **0.35–2.2 min on an H100**, $0.02–0.15 per fit | **yes** (T18) | assortment regret 1.85 pts lower, 95% CI [1.30, 2.40] (T15, sim, 5 datasets). **Holds vs HB over posterior draws** (T34): best draws arm (RFC-S over draws) 1.74 pts behind [1.09, 2.38], Holm p 0.002; incumbent profit forecasts 11–20% low, MNP within 3%. **Not a probit advantage** (T37): an error-component mixed logit fitted to the choices is 0.35 pts behind MNP [−0.18, +0.88], a cross-nested logit 0.27; neither ships in Sawtooth or Conjointly. Truth with heavy shared brand/flavor/pack errors (80% of error variance). Real shelves [RP] (Trivago, J = 25, 20k-user panel, T24): no error correlation beyond tastes; MVP ties a panel mixed logit (±0.007 nats per choice) |
| **Large shelf CBC**, J = 60, N = 1,000, 12 tasks, line + price decision | Model + GPU | HB-MNL + SoP / RFC-S (point estimates): fit 1.3–1.8 min (T4); none over-predicted by 3–7 pts | per-task MNP fit **3.7 min on an H100** (about $0.25); share misplaced 1.6–2.2× lower | **yes** (T31) | vs the documented default: line + price profit +1–2% vs SoP at m = 6 (Holm p 0.02, both truths, 10 reps), +2–4% vs RFC-S. **Vs HB over posterior draws: tie** on shares and decisions; MNP's profit forecasts less biased under correlated substitution (+3% vs −7 to −9%, 5 reps). Does not lose on a mixed-logit truth |
| **Small CBC**, J ≤ 6, mixed MNP | Model | HB-MNL + RFC-S (point estimates): about 5% cost regret at every N from 50 to 1,500, a bias floor that more respondents do not lower | MVP fit 10–30 s on a T4 at N = 50–200; 0.2–1.6% cost regret already at **N = 50** | — | decisions at any sample size: RFC-S at N = 1,500 is still worse than MVP at N = 50, so the sample-size ratio is unbounded (> 30× at N = 50, grid-limited) (T20, sim). Against RFC-S over posterior draws the floor about halves, still above MVP on G1 (+4.5 pts, p 0.008), not significant on G2 (T35); recovers σ and the error correlation that RFC gets wrong by construction (T1). Real stated choice [SP] (Swissmetro, J = 3, T22): MVP best holdout log-likelihood at N = 100–468 but by only 0.001–0.043 nats per choice over RFC-S; no error correlation in that data, so no floor |
| **Dependence across subsets in decision search** (choose m of N: baskets in MBC, assortments in shelf CBC) | Model + engine | the analyst declares groups before the fit (coded subsets in MBC; nests, or RFC's attribute errors, in CBC) and independence across them; each candidate is then a cheap closed form | the full error correlation is estimated, so no grouping is declared; each candidate is one orthant per item or pattern, and the engine makes brute-force search over candidates practical (3.6–20× OVUS, T15; about 500× QMC, T2) | — | decisions on candidates that span groups: MBC T2/T14 (118–157 fewer flips of 240); real MBC (T21, takeaway baskets): coded subsets equal independence on pairs that span blocks, where MVP is 0.13–0.27 pts better; inside a block coded subsets are 0.03–0.24 pts better. CBC vs RFC T15/T20. Not vs a structural nested logit (untested); a cross-effects logit that estimates every pair tied MVP (T19) |
| **Orthant screening in decision search** (population shares, dim = shelf size) | Engine | OVUS | engine **3.6–20× faster** at equal decision adequacy, gap growing with dimension (T15) | — | speed. Real d = 24 shelf shares (Trivago, T24 [RP]): "high" 2.4× OVUS with lower median \|ΔP\| (0.0011 vs 0.0036); "highest" 0.00024, the only method with max share error under 0.005 |
| **Scoring pattern probabilities** on a near-singular Σ, d = 8–16 | Engine | OVUS: 1.8–3.2e-4 s/row, median \|ΔP\| 0.0007–0.0015. SciPy: 1.1–1.8 s/row | engine "high": **3–6e-5 s/row**, median \|ΔP\| 0.0034–0.0048; "highest": 0.9–2.0e-4 s/row, 0.0022–0.0029 | — | speed: 5–6× OVUS, 28,000–37,000× SciPy ([mvprobit benchmarks](https://github.com/sign-of-fourier/multivariate-probit/blob/main/docs/benchmarks.md); engine times remeasured 2026-10-19). **Real d = 21 (T21 [RP], takeaway basket patterns, median P 5e-5): 3× OVUS, but median \|ΔP\| 1.2–1.5e-5 vs OVUS 0.4–1.5e-6, and "high" returns P = 0 on 4 of 200: fails the accuracy guard for likelihood scoring** |
| **Few high-dimensional decision queries** (MBC) | Engine | QMC | engine about **500× faster** (T2) | — | speed |
| **Brand-side line and build-and-place search** (GA over lines of up to 6 in 5 store clusters; orthants of d = 18–31) | Model; engine as the GA's evaluator | logit (LC-MNL share of preference): 0.91 / 2.32% regret at 300 s (est / stress truth). RFC on 8 CPU cores: 2.49 / 3.60% | MNP, engine on a T4: **0.35 / 0.75%** at 300 s; 0.35 / 1.87% already at 60 s, where GHK on 8 cores is at 2.08 / 4.50% | — | decisions (T25, truth estimated from dunnhumby soft drinks [RP], 2 seeds, every gap under 3 $ per 1,000 trips). Logit keeps more near-duplicate client SKUs on the same shelf: cannibalization 15–31% vs 13–25% under the stress truth |
| **MNP likelihood evaluation** (one choice orthant per row, d = J − 1 = 4–64) | Engine | OVUS (MACML's approximation), same CPU core: 104 µs → 1.4 ms per row, median \|ΔP\| 5e-4 → 2.4e-3; 90th-percentile \|Δlog P\| 0.011 → 0.23 | engine v0.3.1 ("highest"): **49 µs → 1.4 ms**; the fast engine (private prototype): **~45 µs → ~2.0 ms**; both median \|ΔP\| 2e-4 → 4e-5, 90th-percentile \|Δlog P\| ≤ 0.007 at every d | — | speed: engine v0.3.1 1.5–2.1× OVUS up to d = 32 (equal at 64); the fast engine ~2.3× OVUS at d = 8, ~1.2× at 32, ~1.5× slower at 64. Lower error at every d for both. GHK needs 6–23× the engine's time for the same accuracy from d = 16; SciPy 1.9 s per row at d = 64. Fit bias against the known truth (J = 10, a near-substitute nest at r = 0.97, none declared): fast engine 0.42 SE worst parameter, OVUS 0.48, engine v0.3.1 1.05; part-worths ≤ 0.15 SE for all three. An engine fit (J = 5) is within 0.28–0.33 SE of the GHK MLE (T27, sim, exploratory). At J = 60 on a GPU it is not a usable fit likelihood (T31): GHK is faster to the same fit |
| **High-dimensional orthants**, d = 32–256 (MNP choice orthants, no fit) | Engine | OVUS. RMSE of P 3.1–4.3e-3 on a random Ω (biased high: +2e-3, too high on 62–77% of rows), 2.9–4.0e-3 on shared brand / flavor / pack errors; SD of log P 0.23–0.36 (random Ω). One CPU core 0.18 → 24.4 ms per row (d = 8 → 256). GPU per orthant, d = 128 / 256: T4 375 / 2,913 µs, H100 185 / 1,416 µs | "highest": RMSE 5.5e-5–1.3e-4 (random Ω), 1.6–1.9e-3 (shared); SD of log P 0.0014–0.0047. CPU 0.13 → 19.4 ms per row. GPU d = 128 / 256: T4 150 / 549 µs, H100 37 / 173 µs | — | accuracy: RMSE 24–78× lower on a random Ω, 1.8–2.5× on shared errors ("high" is worse than OVUS there). Speed: CPU about OVUS's at d = 64–128, 1.3× faster at 256; GPU 2.5× (T4) and 5× (H100) at d = 128, 5–6× and 8–10× at 256; at d = 64 the GPU margin depends on batch size. OVUS's cost per doubling of d rises (1.8× → 5.6×) while the engine's settles near 4×, so the gap widens with d. 100 rows per cell against GHK at 2^16 points; no fit |

## CBC

### Shelf CBC with near-duplicates, J = 20 (enabled)

- **Source.** The model wins the decisions; the GPU makes the fit practical; the engine speeds up the decision
  search that follows. The engine is not used in the fit: on the 240-dimensional panel orthant it is about 5 nats
  per respondent off (T18 side check).
- **Speed/scale.** The multinomial probit fit used to take 4.5 h on an L4 (T4) or 19–27 min on an H100 (T15),
  against 3–4 min for HB-MNL on CPU. T18 replaced the nested likelihood with one Genz-ordered GHK orthant per
  respondent: 0.35 min (1k draws) to 2.2 min (16k draws) on an H100, $0.02–0.15 per fit, 1.5–10× faster than HB
  in wall time.
- **Win.** Assortment regret 1.85 pts lower than HB-MNL + RFC-S, 95% CI [1.30, 2.40] (T15, sim). Under a logit
  truth it ties or slightly beats the incumbent, so it does not invent similarity.
- **Accuracy guard.** T18's fit recovers the true parameters (joint Wald p 0.85–0.88); with non-normal tastes a
  Gaussian copula keeps it to one orthant with share error within 0.014 pts of the exact arm.
- **Evidence:** simulation. A real stated-shelf CBC with a holdout is the open gap. Against HB over posterior draws it holds (T34): RFC-S over
  draws is 1.74 pts behind, 95% CI [1.09, 2.38]. Draws fix the readout's overconfidence but add no substitution
  structure, which is what this truth is heavy in (at J = 60, with a milder truth, that readout tied MNP, T31).
- **What wins (T37).** Estimating the dependence, not the probit. An error-component mixed logit (normal error
  components per brand / flavor / pack level, simulated ML on an H100, 250 × 500 draws, 1.6–3.8 min) is 0.35 pts
  behind MNP (95% CI [−0.18, +0.88]); a pooled cross-nested logit is 0.27 behind. Both close 80–85% of the
  incumbent's gap. MNP keeps the profit forecast: within 3%, against −8 to +1% (EC) and +11 to +18% (CNL). Under
  fewer draws (200 × 50) the EC fit collapses its error components and makes the incumbent's k = 6 error.

### Large shelves, J = 20–60 (enabled; win against the documented default, tie against HB over draws)

- **Source.** Model + GPU for the fit. The engine has no role at this size: as the fit likelihood at d = 60 its
  error grows where the optimizer takes it, and GHK on the GPU reaches the same fit sooner (T31).
- **Speed/scale.** Per-task composite fit (one d = J orthant per choice, tastes folded into the covariance, GHK at
  1,024 points): 1.1–1.8 / 6.5–7.1 / 8.6–15 min at J = 20 / 40 / 60 on an H100, 3.7 min at J = 60 with a looser stop
  at the same share error. On an 8-core CPU the same fit projects to about 7 h. HB-MNL: 1.3–1.8 min (T4).
- **Win (against the documented default, point estimates).** Holdout share misplaced 1.6–2.2× lower in all 14 fits
  (HB-MNL over-predicts "none" by 3–7 pts). Line + price decision, 10 reps: +1–2% of optimum profit vs SoP at
  m = 6 (Holm p 0.02, both truths), +2–4% vs RFC-S; not shown at m = 8 vs SoP.
- **Tie (against HB over posterior draws).** Share error 4.1–5.6 vs MNP 4.6–5.6 pts; no decision cell differs
  (est, stress and mixed-logit truths, 5 reps). What remains: profit forecasts under correlated substitution
  (HB over draws −7 to −9% under the stress truth, MNP about +3%).
- **Guards.** On a mixed-logit truth (HB-MNL's own model) MNP does not lose. Line size is not a scale axis: greedy
  + swap is near-optimal for every arm (T30). A compartmentalized incumbent (one study per pack format, calibrated
  to sales) does no better than full-shelf HB-MNL.
- **Evidence:** simulation; every probit truth is our generator.

### Brand-side line and build-and-place search (T25)

- **Source.** Model; the engine is the GA's evaluator.
- **Speed/scale.** Same GA, same wall-clock budget, only the share evaluator differs. Shelves of 17–25 competitors
  plus a line of up to 6 give orthants of d = 18–31. In 60 s the engine (T4) completes about 18k shelf evaluations
  and 600 generations; GHK on 8 CPU cores completes 11k and about 50.
- **Win.** Regret at 300 s, estimated / stress truth: engine 0.35 / 0.75%, logit 0.91 / 2.32%, RFC (CPU) 2.49 /
  3.60%. The engine leads GHK early (0.35 vs 2.08% at 60 s on the estimated truth); GHK ties by 300 s on the
  estimated truth and is still behind on stress (1.52%). Logit and RFC are limited by the model, not the hardware:
  RFC on a T4 lands where RFC on CPU does.
- **Caveats.** Two seeds (ranges, no CIs). Every gap is under 3 $ per 1,000 trips. The estimated truth has Σ = I,
  so its probit-vs-logit gap is the error distribution only; the stress truth is assumed.

### Small CBC, J ≤ 6

- **Source.** Model only; at this size the fit is not the bottleneck. At N = 200, MVP takes 23–29 s on a T4 GPU, against
  HB-MNL 25–28 s plus RFC-S tuning 9–18 s on one CPU core (T20).
- **Sample size.** HB-MNL + RFC-S has a cost-regret floor of about 5% (fitted 4.95 and 5.02 on the two correlated
  truths) that does not fall between N = 50 and 1,500. MVP is at 0.2–1.6% from N = 50, 3–5 points better on the
  same datasets at N = 50–200, with every CI above 0. There is no crossing, so no finite "fewer respondents"
  multiplier: RFC-S at N = 1,500 is still worse than MVP at N = 50. Under a logit truth neither method has an edge
  (T20, sim, R = 10; supersedes T5's two-point reading, whose "N ≥ 720" was a pass threshold).
- **The floor is not a tuning artefact.** RFC-S's tuning often pins the attribute σ at zero, which collapses it to
  plain HB logit. Wider bounds give identical decisions. A generous per-attribute RFC (not Sawtooth practice)
  narrows the gap on the strong-similarity truth only. Even RFC tuned to the true shares of the decision scenarios
  stays at 3.7–4.0% against MVP's 0 (T20 floor check, 5 replicates).
- **Not yet tested against a structural incumbent** fitted to the choices (nested or cross-nested logit). In MBC,
  the structural cross-effects logit tied MVP (T19).
- **Readout (T35).** Against RFC-S over HB posterior draws the floor about halves (pooled ≈ 5.4 → 3.5 points;
  wrong picks 35 → 20 of 60 datasets) and stays flat in N. It is still above MVP at N = 50: significant on G1 at
  N = 1,500 (+4.5 points, p 0.008), not on G2 (+2.3, p 0.14); one cell (G1, N = 150) ties MVP. So the unbounded
  sample-size ratio holds on G1 and is unproven on G2 against the draws readout.
- **Explanation.** RFC's σ is wrong by construction (S1 capped at 2/3, tuned on share fit), so its "why" is wrong
  even when its shares are right. MVP recovers σ and the error correlation (T1).

## MBC (pick-any menus, linked items)

### Beyond the coded-subset cap, k = 6–30 (win against coded subsets, tie against serial cross-effects)

- **Source.** Model. The fit is on CPU in seconds; the engine scores the high-dimensional decision queries.
- **Speed/scale.** Coded subsets enumerate 2^k combinations and Sawtooth caps them near k = 5, so they cannot represent
  a linked set past that. MVP by IFM fits on CPU in seconds at k = 6–12 and stays in seconds to minutes at k = 20–30.
- **Win.**
  - k = 6–12: 28 vs 146 decision flips of 240 (T2, sim); the real dunnhumby holdout (8 items) backed MVP on 4
    disagreements, coded subsets on 0 (T3) [RP].
  - k = 20–30: 50 vs 207 flips of 240 (T14 Part A, sim); a real 24-item baking cluster backed MVP 3 to 0 (T14 Part B) [RP].
- **Untested.** The same comparison against an HB coded-subset incumbent (Sawtooth fits MBC by HB).
- **Which incumbent.** Sawtooth's own wording (checked 2026-10-24): Orme (2010, *Menu-Based Choice Modeling Using Traditional Tools*) calls the exhaustive-alternatives (combinatorial) model "practically limited to use with smaller menu problems that don't include very many options", skipped it at 256 combinations ("huge data matrices and glacial run times") and recommends the serial cross-effects model as "a good balance between flexibility and soundness". The MBC v1.1 manual (2016) says most projects have too many alternatives to code the whole menu exhaustively, advises coding "logical sections" (strong substitutes) that way, and calls 515 outcomes too many for HB; its examples use 3-item sections (8 outcomes). Neither gives a numeric cap; the ~5-item / ~36 / ~75 figures above are from an earlier, uncited source. So for large menus Sawtooth's recommended incumbent is serial cross-effects, not
  coded subsets; an all-pairs cross-effects logit tied MVP on real baskets (T19) [RP].
- **The switch point.** Sawtooth changes model with menu size because exhaustive coding grows as 2^k (Orme 2010
  stopped at 256 combinations, 8 items; the MBC manual calls 515 outcomes too many for HB), and gives no numeric
  switch point. At k = 6–12 an analyst picks logical sections (coded subsets: 146 vs MVP's 28 flips of 240, T2)
  or serial cross-effects (untested at this size). MVP is one model at every size.
- **Against serial cross-effects (T33): tie.** On T14's menus (k = 20 / 30, 80 datasets, 240 decisions) a pooled
  serial cross-effects logit flips 49 decisions vs MVP-IFM's 50, regret gap −0.001 points (SE 0.046). Fits in
  1-3 s. MVP's holdout fit is better by 0.02-0.04 nats per menu, which moves no decision. Not covered: respondent
  heterogeneity (Sawtooth fits it by HB) and an analyst-chosen item order.

## Across subsets (CBC and MBC)

### Dependence across subsets in decision search

- **Source.** Model + engine. The incumbents keep each candidate cheap by declaring independence:
  - coded subsets in MBC are exact within a block of ≤ 5 items and independent between blocks;
  - a nested logit allows one tree of nests, with no correlation across nests;
  - RFC adds one attribute-structured error and is tuned on holdout shares.

  The grouping is chosen before the fit, and every later decision search inherits it.

  MVP and MNP estimate the error correlation instead, so a candidate that spans groups is still scored with the
  dependence intact. Scoring costs one orthant query per item (shelf shares) or per pattern (MBC). Choosing m of N
  is C(N, m) candidates, so brute force is practical only if each query is fast: that is the engine's role.
- **Speed/scale.** The engine screens 3.6–20× faster than OVUS at equal decision adequacy, rising with orthant size
  (T15). It is about 500× faster than QMC for high-dimensional MBC queries (T2).
- **Win.**
  - MBC: once a linked set exceeds the cap it has to be split across subsets, and decisions flip: 146 vs 28 of 240
    (T2), 207 vs 50 (T14 A). Real holdouts back MVP 4–0 (T3) and 3–0 (T14 B) [RP].
  - CBC: against HB-MNL + RFC-S, assortment regret is 1.85 pts lower (T15). In small CBC, RFC-S has a ~5% floor
    (T20).
- **Boundary.** An incumbent that estimates the dependence from the choices is a different case. The MBC
  cross-effects logit (210 pairwise parameters) tied MVP on real takeaway baskets (T19) [RP]. In shelf CBC an
  error-component mixed logit and a cross-nested logit fitted to the choices came within 0.27–0.35 pts of MNP on
  T15's assortment (T37). Neither ships in Sawtooth or Conjointly.
  - With similarity on crossed attributes (flavor and pack in T1/T5/T20), one tree can hold only one of them. A
    cross-nested logit needs the allocations declared by hand.

## Engine

- **Screening speed.** 3.6–20× faster than OVUS at equal decision adequacy in shelf search, rising with orthant size
  (T15, H100 and T4).
- **Scoring speed.** On a near-singular Σ at d = 8–16: "high" 3–6e-5 s/row (median |ΔP| 0.0034–0.0048), "highest"
  0.9–2.0e-4 s/row (0.0022–0.0029), OVUS 1.8–3.2e-4 s/row (0.0007–0.0015), SciPy 1.1–1.8 s/row. All three
  approximations sit inside a 0.005 decision floor at the median.
- **High-dimensional queries.** About 500× faster than QMC for a few high-dimensional MBC decision queries (T2).
- **MNP likelihood (T27, exploratory).** On one CPU core, engine v0.3.1 ("highest") costs 49 µs → 1.4 ms per
  choice row at d = 4–64 and the fast engine (private prototype) ~45 µs → ~2.0 ms, against OVUS 104 µs → 1.4 ms.
  Both engines have lower error at every d: median |ΔP| 2e-4 → 4e-5 vs 5e-4 → 2.4e-3, and 90th-percentile
  |Δlog P| at most 0.007 vs OVUS's 0.011 → 0.23 (the likelihood sums log P). Matching their accuracy costs GHK
  6–23× the time from d = 16. An L-BFGS fit converges in 35–36 iterations and lands within 0.28–0.33 SE of the
  GHK MLE (J = 5, N = 1,000). Against the known truth at J = 10 (a nest at r = 0.97, none declared), the fast
  engine's worst fit bias is 0.42 SE, OVUS's 0.48 and engine v0.3.1's 1.05; part-worths ≤ 0.15 SE for all
  three. Engine v0.3.1's near-duplicate cutoff stalled an actual L-BFGS fit at J = 10.
  - Near-substitute nests (correlation near 1) are the weak case for engine v0.3.1: up to 5 SE bias on a
    3-alternative nest at r = 0.97. A private prototype with an exact rewrite of analyst-declared nests brings every
    case tested to 0.06–0.21 SE, where OVUS reaches 5.35 SE on a 3-alternative nest at r = 0.9. Each rewritten term
    is a within-nest winner's probability, so near-substitutes stay in the model rather than being dropped.
- **High dimension (d = 32–256, no fit).** On MNP choice orthants, "highest" has 24–78× lower RMSE of P than OVUS
  on a random Ω, where OVUS is biased high by about 2e-3, and 1.8–2.5× lower on shared brand / flavor / pack errors,
  where "high" is worse than OVUS and "highest" has a few tail rows (worst −9.6e-3 at d = 32). On one CPU core it
  is about OVUS's speed at d = 64–128 and 1.3× faster at 256. On a GPU it is 2.5× (T4) to 5× (H100) faster at
  d = 128 and 5–6× to 8–10× at 256; at d = 64 the margin depends on batch size. OVUS's cost per doubling of d rises
  with d, the engine's does not, so the gap widens. GPU and CPU values agree to 1e-15.
- **Near-clone shelves (T36).** As the MNP likelihood at J = 10 with a clone family of 2–5 at r = 0.97–0.995, the
  engine with its near-duplicate setting off is within OVUS + 0.3 SE of bias in all 9 cells and 1.9× faster; the
  release default reaches 2.24 SE (r 0.97, family 5). One row in 20,000 came back non-finite (a well-conditioned
  block plus a near-independent coordinate, not a clone), which kills T36 as specified. A private revision for
  block-structured matrices, with OVUS as a guard on rows with P ≤ 0, passes all 9 cells on a fresh seed at 2.2× OVUS's
  speed (OVUS 0.85–1.03 SE on families of 5, the engine 0.61–0.83).
- **Its niche.** Many high-dimensional queries in a huge search space, where speed is a sample-size multiplier at a
  fixed budget, and cross-sectional MNP likelihoods at small J against OVUS (T27). Panel likelihoods with respondent
  random effects stay with GHK (T18).
- **Not a GPU fit likelihood at J = 60 (T31).** At the true parameters it overstates log P by 0.06 nats per choice;
  at its own optimum by 0.61, so a fit drifts to where it is most optimistic. Running it first and polishing with
  GHK, or keeping it anchored to GHK's value and slope, was slower than GHK from scratch, which reaches the same
  point in 11 evaluations.
- **Boundary.**
  - Against a shared-draw simulator on an exactly enumerable shelf problem, on one core, the simulator's screen
    reaches the exact optimum in 68–75 s; the engine's screen takes about 200 s or stalls 0.26% short (T26). In a
    GA under a fixed wall-clock budget on a T4, the engine ended at least as good as the simulator, which stalls
    on sampling noise (T25).
  - Sign-frustrated and low-rank small-P matrices (MVP-like patterns) can come back at P ≤ 0, where OVUS and GHK do
    not (T21, T27). MNP choice orthants are mostly positive. Rerun on T21's 200 real patterns (d = 21, median P
    4–9e-5, 2026-10-26) [RP]: "highest" is 1.5× OVUS's speed at 5–8× its median |Δlog P| (0.10–0.15 vs
    0.016–0.021); the T36 block revision matches OVUS's error (0.014–0.036) at about OVUS's speed. No rule for
    sending hard rows to OVUS pays here, because half or more of the rows are hard.

## Candidates (untested)

Cells we expect to show an advantage but have not tested. Listed only where the expected advantage is medium or
higher.

| cell | source | expected advantage | what would test it |
|---|---|---|---|
| **HB-MVP for stated MBC** (respondent random effects) | Model + GPU | Medium–high. The T2/T14 wins should carry over, and individual pick-any patterns are no longer pooled. The per-respondent panel likelihood is the same compute problem T18 solved for MNP (one orthant per respondent, tastes integrated analytically) | T14-style simulation with respondent heterogeneity, against HB coded subsets |
| **Real stated MBC** (designed menus, not baskets) | Model | Likely the T14 pattern. Menus are designed and prices randomised, so cleaner evidence than revealed baskets | the SP evidence the MBC claim lacks (T3 / T14 B are RP baskets): a real stated MBC dataset with a holdout |
| **Near-clone line extensions** (a new SKU nearly identical to one on the shelf; cannibalization within the family) | Model + engine | Medium–high. This is the near-1 nest case: engine v0.3.1 reached 5 SE bias on a 3-alternative nest at r = 0.97, and the prototype with declared nests 0.14 (T27). Each rewritten term is a family member's win probability against the rest of the shelf, so within-family cannibalization is computed directly instead of being inflated into σ (RFC) or dropped by the analyst | a T15 / T25-style shelf with clone SKUs at ρ = 0.95–0.99: cannibalization and line-decision regret for engine v0.3.1, the prototype, OVUS and GHK, against the truth |
| **Consistent screening across assortments with near-duplicate families** | Engine | Medium. With its fixed near-duplicate cutoff, engine v0.3.1 changes how it treats a family when a candidate shelf adds or drops a near-duplicate, so neighbouring candidates can be scored by different approximations; the prototype has no cutoff and costs the same (0.88–1.46×, T27) | a T15 / T26 screen on shelves with near-clone families: ranking flips against GHK, engine v0.3.1 vs prototype vs OVUS at equal time |
| **Gradient-based price and margin optimization on near-duplicate shelves** | Engine | Medium. Shares from the prototype are smooth in prices and correlations, so an optimizer can use exact gradients. Engine v0.3.1's shares have jumps around near-duplicate families (T27 scans), and OVUS's variable ordering can switch as prices move. Caveat: GHK with fixed draws is also differentiable (autograd), and the shelf orthant's dimension includes every competitor, not just the line, so the engine's edge here is speed at its accuracy, not access to gradients. Caveat: the prototype still makes one discrete internal choice, which flipped under tiny parameter changes on rewritten nest terms (T27 follow-up); on shelves with negative correlations it could flip as prices move | L-BFGS on shelf margin over prices with near-duplicates: time to the optimum and regret, prototype vs engine v0.3.1 vs OVUS vs GHK |
| **Standard errors for an MNP fit** | Engine | Medium. Clients want SEs. A deterministic, smooth likelihood gives a Hessian without simulation noise; with GHK the SE pass can dominate the fit's time (about 18 of 20 min at d = 12 for MVP). Caveat: the one J = 10 prototype fit ended in an undiagnosed line-search failure (finite-difference gradients), so smoothness at the Hessian scale is unverified | SE coverage and time to SEs, prototype engine vs GHK sandwich vs MACML, on a T27-style MNP |
| **HB-MNP / HB-MVP by Gibbs** (fully Bayesian) | GPU | Medium. Gibbs data augmentation is truncated-normal draws, which parallelise on a GPU; the model case is the same as the frequentist fits above | timing against a CPU Gibbs sampler at J = 20 |

## Revealed-preference results (not the focus)

Kept for the record and for a later RP product, should one fit. Each is on real RP data.

- **T3, T14 Part B (dunnhumby baskets):** MVP's holdout backed it over coded subsets on 4 of 4 and 3 of 3
  disagreements (8 and 24 items).
- **T19 (takeaway baskets):** MVP far better than independence; an all-pairs cross-effects logit tied it.
- **T21 (takeaway baskets, 21 groups):** MVP beat coded subsets by 0.11–0.36 nats per order and 0.16–1.31 pts on
  top-10 bundles; the engine failed the accuracy guard on pattern probabilities.
- **T24 (Trivago, J = 25, 20k-user panel):** no error correlation beyond tastes; MVP tied a panel mixed logit.
  Engine shares 2.4× OVUS with lower error.
- **T25 (truth estimated from dunnhumby soft drinks):** MNP + engine GA ahead of logit and RFC on line and
  placement, every gap under 3 $ per 1,000 trips.

## The common thread

Every advantage here is in a case practitioners can't keep small:
- the coded-subset cap binds;
- the analyst has to declare independence across groups to keep each candidate cheap;
- or the shelf and its decision space are too big.

That is also where the GPU fit (T18) and the engine's speed matter most. The advantage holds against incumbents
that bolt similarity on or declare it away. Against one that estimates the dependence from the choices, it has
so far been a tie (T19 in MBC, T37 in shelf CBC on picks; MNP keeps the profit forecast). In shelf CBC it holds against the incumbents' documented readout (HB point estimates);
against HB simulated over its posterior draws it tied at J = 60 (T31) and held on the J = 20 assortment, where
the truth's substitution structure is heavy (T34).
