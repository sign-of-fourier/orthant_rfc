# T63: very large menus (k = 60-100), menu probit vs HB serial cross-effects

Registered 2026-11-21 (step 0 approved; scoped grid and criteria set by the user 2026-11-21). Tests M8 of `conjoint/docs/MARKETING_STRATEGY.md` "MBC". M6 (complements) and M7
(mid-size menus) are not re-tested: T33 (k = 20 / 30, pooled serial cross-effects) and T39 (k = 8-30, HB serial
cross-effects, tastes that differ across people) already answered them (ties; after the PPL fix, ahead on regret by
+0.53 pts [+0.27, +0.78]).

## Why

Sawtooth's recommended model for large menus is serial cross-effects (Orme 2010; MBC manual): one logit per item
with other items' prices and earlier items' picks as predictors. Its parameter count grows as k²: k(k + 1) +
k(k - 1)/2 = 1,365 at k = 30, 5,430 at k = 60, 15,050 at k = 100. A survey of 1,000 people x 10 menus gives 10,000
menus. Our menu model (PPL, Choson's MBC fit) has one correlation per pair plus a taste structure, fitted by pairwise
likelihood on CPU. At k = 30 the two tied (T33, T39). The claim is that past 30 items serial cross-effects overfits
and ours holds.

## Literature (checked 2026-11-21)

No published simulation of serial cross-effects overfitting at large k was found. Practitioner guidance:
"simpler models with fewer cross-effects work better; only include significant effects" and "N = 1,000 is a good
starting point" for cross-effects (Researchscape, MBC guide). Orme (2010) calls the exhaustive model practical only
for small menus and serial cross-effects "a good balance between flexibility and soundness"; no size limit is given.
So the incumbent as practised is serial cross-effects with selected cross-terms, not all of them: arm 3 below.

## The four checks (memory: test the edge metric)

1. **Edge claimed.** At 60-100 items our fit's decisions stay as good as at 30; serial cross-effects' get worse as
   its cross-terms outgrow the data, or its selection drops real effects.
2. **Metric.** T39's: regret on menu decisions against the truth (best pair, best triple, TURF-4, same-basket add-on,
   next-visit retargeting, period reach), material flips (regret > 0.5%), |dP| on pair joint probabilities, holdout
   log-likelihood per menu. Overfitting readout: in-sample minus holdout log-likelihood per menu, by arm and k.
3. **Data contains it.** Simulated, known truth: T39's truths scaled to k = 60 / 100 (pick-any items; tastes and
   within-visit correlation in groups).
4. **Why not known.** Selection or ridge shrinkage may keep serial cross-effects honest at k = 100; PPL's pairwise
   likelihood has k(k - 1)/2 pairs (4,950 at k = 100) and its taste structure was 0.11 off at k = 30 (T39). Either
   could lose.

## Truths (T39's, scaled)

H1 tastes only, H2 within-visit correlation only, H3 both (main pool); H0 null and HLC (serial-logit home) as
guards. Groups of related items (T39's `structure(k)`), tastes as a rank-2 factor plus diagonal at k >= 30.

## Arms

| arm | what | parameters at k = 100 |
|---|---|---|
| PPL | Choson's MBC fit (pairwise likelihood, persistent tastes + within-visit correlation) | k + 1 + taste + pairs |
| HB-SCX full | T39's arm: random intercepts + own price per person (2k, full covariance), all cross-terms pooled with a ridge (T39's C = 100) | 15,050 pooled + 200 random |
| HB-SCX selected | as practised: cross-terms kept only where a pooled screen finds them (abs z > 1.96), then the same HB | screen-dependent |
| HB-IL | HB independent binary logits (floor: no cross-terms) | 200 random |

## Settings (scoped grid, 2026-11-21; replaces the 4-cell plan)

Two cells: k = 100 at N = 1,000, and k = 60 at N = 300 (small samples are where overfitting shows). Each N x 10
menus + 4 holdout menus; 3 price levels. Truths: H3 x 5 reps (the main result); H0 and HLC x 3 reps each (guards).
11 datasets per cell, 22 in all, x 4 arms (PPL, HB-SCX full, HB-SCX selected, HB-IL) = 88 Modal CPU containers (4
cores), HB at 20,000 iterations. The truth's decisions are computed in each arm's container (about 9 s at k = 100).
TURF-4 exhaustive at k = 60 (487,635 sets); greedy at k = 100, same rule for truth and every arm.

Per-container timeouts, about 1.5x step 0, no retries; a timed-out container is reported as a failure of that arm
on that dataset, not rerun: k = 100 PPL 2,400 s, HB arms 1,000 s; k = 60 / N = 300 all arms 600 s.

Cost at $0.0000702/s. Maximum: k = 100, 11 x 2,400 + 33 x 1,000 = 59,400 s; k = 60, 44 x 600 = 26,400 s; 85,800 s =
about $6.02. Expected: k = 100 about 11 x 1,470 + 33 x 620 = 36,600 s; k = 60 / N = 300 (PPL scaled by pairs and N,
HB by k and N) about 11 x 160 + 33 x 120 = 5,700 s; about 42,000 s = about $3. k = 60 was not timed in step 0; the
exhaustive TURF at k = 60 is the unmeasured piece (estimated 1-2 minutes per container, about +$0.40
expected; inside the 600 s timeouts). Script: `t63.py::grid`, results `out/scores/`, summary `out/summary.md`.

**Given up by scoping.** No same-code k = 30 point (the anchor is T39, a different script and grid); no k = 60 at
N = 1,000; no H1 / H2 breakdown; the claim is about H3 (tastes and within-visit correlation together) only.

## Criteria (set by the user 2026-11-21, per T39)

- **Main.** H3 only, each cell separately (k = 100 / N = 1,000; k = 60 / N = 300). PPL vs the better of the two
  HB-SCX arms per decision type: WIN if PPL's mean regret is lower, Holm p < 0.05 (MATERIAL if > 0.5 pts or >= 10%
  fewer material flips); TIE if not significant and the gap is under 0.1 pts; LOSE if the incumbent is
  significantly better. Regret differences reported as points with 95% CIs.
- **Overfitting, reported.** Each arm's in-sample - holdout log-likelihood per menu, by cell (fit on 10 menus,
  4 holdout menus per person). Each arm on its own scale: HB arms the exact menu likelihood (mean over 100 kept
  draws), PPL the sum of item margins (the full menu probit likelihood at k = 100 is not computed). Read each arm's
  gap against itself, not across arms.
- **Calls.** Decision calls as above; a gap that is neither significant nor under 0.1 pts is reported as
  inconclusive.
- **Guards.** H0: PPL no more than 24 flips worse than HB-IL. HLC: PPL no more than 24 flips worse than HB-SCX.
- Claims about these truths, these two cells and this menu shape (pick-any items, no pick-one sections) only.

## Step 0 (run first, then stop and report)

Timing at k = 100, N = 1,000, H3 (timing does not depend on the truth): PPL fit, the three HB arms at 2,000
iterations (x10 for 20,000), model sampling and decisions (greedy TURF), and the truth's decisions. Modal CPU, 4
cores, 5 containers (one per arm + truth), 3,600 s timeout each, no retries: maximum 5 x 3,600 s x $0.0000702 = about
$1.26 (approved at $1.01 for 4; the truth container added). Then a cost estimate for the full grid, for approval.
Script `t63.py`, results `out_step0.json`.

## Step 0 result (2026-11-21, about $0.15; `out_step0.json`)

k = 100, N = 1,000, H3, one container per arm (4 CPU cores). PPL fit 1,457 s (the pair loop; sampling and decisions
3 s). HB arms at 2,000 iterations: 52-59 s of sampler + 1-7 s pooled fit, so about 530-600 s at 20,000; sampling and
decisions about 12 s. The screen kept 1,598 of 14,850 cross-terms (11%). Truth's decisions 9 s. All within the
3,600 s timeouts.

**Full-grid estimate (for approval).** 4 cells (k = 30, 60, 100 at N = 1,000; k = 60 at N = 300) x 5 truths x 5 reps =
100 datasets x 4 arms = 400 containers. Scaling PPL with pairs (k^2) and HB about linearly in k: about 3,100 s per
dataset at k = 100, 1,500 at k = 60, 500 at k = 60 / N = 300, 600 at k = 30; about 144,000 container-seconds, about
$10 expected. Maximum, with timeouts of 2,400 s on the 25 PPL containers at k = 100 and 1,200 s on the other 375:
510,000 container-seconds x $0.0000702 = about $36. Not run; the user sets the criteria first.

## Grid result (2026-11-21, about $3.85; `out/scores/`, `out/summary.md`)

85 of 88 jobs scored; 3 hit their timeouts and were not rerun (PPL H0 rep 2 and PPL HLC rep 1 at k = 60 / N = 300,
600 s; HB-SCX HLC rep 0 at k = 100, 1,000 s). All 40 H3 jobs scored. The PPL fit at k = 60 / N = 300 took about 400 s,
not the 160 s estimated: the pair loop costs per pair, not per respondent. 54,900 container-seconds including the
timeouts.

Fix after the run, scoring only: at k = 100 the greedy TURF set of a model can have a higher true reach than the
truth's own greedy set; the unsigned subtraction wrapped (one value 4.6e13). Such cases now score 0 regret (`t63.py`
`score_greedy`; the summary applies the same rule to the stored scores). No fit was rerun.

**Main (H3, 5 datasets per cell): no WIN and no LOSE under the registered criteria.** Incumbent - PPL regret, pts
(> 0: PPL better), Holm over the 6 decisions:

| decision | k = 100 / N = 1,000 | call | k = 60 / N = 300 | call |
|---|---|---|---|---|
| best pair | +4.97 [+0.14, +9.80], Holm p 0.28 | inconclusive | -0.49 [-6.49, +5.51] | inconclusive |
| best triple | +2.08 [-5.79, +9.95] | inconclusive | +0.40 [-10.97, +11.77] | inconclusive |
| TURF-4 | +0.15 [-0.29, +0.58] (vs selected) | inconclusive | -0.01 [-0.33, +0.31] (vs selected) | TIE |
| add-on | +1.45 [-0.33, +3.24] | inconclusive | +0.60 [-5.50, +6.70] (vs selected) | inconclusive |
| retargeting | -0.09 [-0.73, +0.54] | TIE | +0.57 [-5.44, +6.57] (vs selected) | inconclusive |
| period reach | +0.00 [-0.06, +0.07] | TIE | +0.02 [-0.06, +0.09] (vs selected) | TIE |

Incumbent is HB-SCX full unless marked. Mean regret over all decisions, H3: k = 100, PPL 0.80 pts, HB-SCX full 2.23,
selected 2.77, HB-IL 4.03; k = 60 / N = 300, 2.38, 2.92, 3.17, 3.96. Material flips (> 0.5%) of 30: k = 100, 9 vs 16
(full) / 18 (selected); k = 60, 14 vs 16 / 18. Reported (not a registered call), per dataset averaged over decisions:
k = 100, HB-SCX full - PPL +1.43 [-0.33, +3.19], p 0.087; selected - PPL +1.97 [+0.21, +3.73], p 0.036; k = 60,
+0.53 [-2.48, +3.55] and +0.79 [-1.17, +2.75]. The direction favours PPL at k = 100; with 5 datasets and best-pair /
triple regrets that swing by 5-10 pts, the decision-level test is underpowered.

**Guards pass.** Flips on matched datasets: H0, PPL 7 vs HB-IL 7 (k = 100, 3 datasets), 11 vs 11 (k = 60, 2); HLC,
PPL 5 vs HB-SCX 6 (k = 100, 2), 6 vs 6 (k = 60, 2).

**Overfitting readout.** In-sample - holdout log-likelihood per menu, H3: HB-SCX full +7.80, selected +7.21, HB-IL
+6.71 at k = 100; +5.72, +4.85, +4.31 at k = 60 / N = 300; PPL +0.07 / +0.06 (item margins, its own scale). Most of the
HB gap is present in HB-IL, which has no cross-terms: it comes from the 2k = 200 per-person parameters on 10 menus,
and the cross-terms add about 1 nat per menu on top. The gap did not translate into a significant regret loss at
these sample sizes.

**|dP|, H3** (pair joint / next-visit joint, pts): k = 100, PPL 0.255 / 0.231, HB-SCX 0.292 / 0.368, selected
0.303 / 0.316, HB-IL 0.281 / 0.246; k = 60, 0.441 / 0.395, 0.473 / 0.482, 0.448 / 0.404, 0.415 / 0.381.

**Reading.** On these truths and these two cells, the M8 claim ("holds where serial cross-effects overfits") is not
shown: serial cross-effects does overfit in-sample, but the decision-level gap is not significant with 5 datasets
per cell. Not a loss either. This is about H3 at these two cells only.

## Not in this test

- Pick-one sections (a full fast-food menu has them): the per-person sections probit at k = 60+ is a separate
  build and cost question (T62c's fits were about 15 minutes of H100 at 21 items).
- Real menu data.
