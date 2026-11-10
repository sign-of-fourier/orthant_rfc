# T44 · Test next and recommend: the best set vs the top k (pre-registered 2026-11-09)

## Why

User, 2026-11-09: two Optimizer questions next to "Which products to keep", for conversations that go outside strict
conjoint (A/B testing, recommendations): (1) which k variants to test next, (2) which k items to recommend. Same
upload, same fit, a different question. The sales line is "don't test or recommend near-identical products: your 12
best aren't your best 12." Test first if free and fast (user). Plan: conjoint `docs/OPTIMIZER.md` "Test next and
recommend".

Two claims are kept apart in every result:

- **(a) Set vs ranking** (method): picking k as a set vs taking the k best one at a time. Any choice model with
  substitution can do the set search; this is the sales line, not a Chosŏn-only edge.
- **(b) Chosŏn vs HB logit**, both doing the set search (model): the claim the product can make against the
  standard method, as on the ranging page.

Known risk going in: T11 and T13 found that joint uncertainty never changed a decision at N = 1,000 (posterior SDs
too tight; risk sat in one SKU). Test next relies on joint uncertainty, so Step 0 checks for this before anything
else runs.

## World (no new data at N = 1,000)

- The 20-product showcase (`conjoint.cbc.simulate.make_showcase`, seed 20261104): N = 1,000, T = 10, 12 per task +
  none; truth and respondent betas saved (`truth.json`, `truth_betas.npy`). Its fit already exists (H100, 118 s,
  `conjoint.api.showcase`) with HB logit draws. Truth values by 20,000 simulated true shoppers (common draws for
  all arms).
- Candidates: the 20 showcase SKUs at base prices.

## Q1 · What to recommend (slate of k, a person takes at most one)

- Slate value: take rate = 1 - none share with only the slate on the shelf.
- k = 3, 4, 5, 6 (C(20, 6) = 38,760: exhaustive under the truth for the true best slate).
- Arms: Chosŏn set (range optimizer, category mode, goal units); Chosŏn top k (k highest stand-alone take rates);
  HB logit set (share of preference on respondent means, add + swap); HB logit top k.
- Score: true take rate of each arm's slate; regret against the true best slate (points, 95% CI over shopper
  draws); count of same brand / same flavor pairs in each slate (the near-duplicate count).

## Q2 · Which to test next (k arms against a control)

- An arm's conversion: that product alone on the shelf vs none (assumption, stated on the screen). A win: true
  conversion above the control's by more than δ, δ = 0 and 1 point.
- Controls: 5 showcase SKUs at the 30th-70th percentile of fitted conversion (so some candidates beat each).
- k = 3, 4, 5 from the other 19.
- Arms: Chosŏn joint (maximize the chance at least one arm wins, over the fit's posterior draws, add + swap);
  Chosŏn top k by each arm's own chance; top k by point estimate; HB logit joint and top k (its posterior draws).
- Score: the batch holds a true winner (yes / no); the true lift of the batch's best arm.

## Steps

- **Step 0 (local, minutes, then stop and report).** On the existing N = 1,000 fit: posterior SD of each
  candidate's conversion vs the gaps between candidates; how many candidates per control have a chance of winning
  inside (5%, 95%); posterior correlation of conversions within brand / flavor clusters. Q1 runs in full here (no
  refits needed).
- **Step 1 (only if Step 0 shows Q2 is decided by the point estimates at N = 1,000).** Smaller studies, where the
  next test is a real question: subsample the showcase responses to N = 100 and 200, 5 subsamples each, refit on
  CPU. A timing probe on one N = 100 fit first; if the 10 fits project over 1 hour on the box or need a GPU, stop
  and ask.

## Verdicts (set before running)

- Q1 (a): set beats top k by ≥ 0.5 points of true take rate at 2+ of the 4 sizes, CI excluding 0: the sales line is
  shown on the showcase. Otherwise the tab still ships, and the page explains the idea without numbers.
- Q1 (b): Chosŏn set vs HB logit set: claim only where the gap is ≥ 0.5 points with CI excluding 0; else "same as the
  standard method".
- Q2 Step 0: if fewer than 2 candidates per control sit in (5%, 95%), joint = ranking at N = 1,000 (as T13); report
  it and go to Step 1.
- Q2 (a) / (b), Step 1: claim only if the joint pick holds a true winner in ≥ 10 points more decisions than the
  comparison arm (paired, CI excluding 0). Otherwise KILL for that claim; the tab can still ship as a convenience,
  with no claim.
- Points lead, with 95% CIs; no percent-only reporting.

## Step 1 amendment (2026-11-09, before running)

- Fits: showcase responses regenerated (same seed, checked identical), respondent subsamples N = 100 and 200, 5 each
  (`subsample.py`), CPU fits as shipped (`conjoint.cbc.run`, M = 256, HB 20,000). Probe: one N = 100 fit 3.7 min.
- Candidates stay the 20 shelf products (price variants dropped: not needed once N is small). Controls: fitted
  top 3 and fitted ranks 8-12. k = 2, 3, 4; delta = 0 and 1 point.
- Arms (all over shared posterior draws, every batch valued): batch PI (chance some arm wins), batch EI (expected
  best lift over the bar), top k by own chance, top k by point; HB logit batch PI and top k by point. Ties at random.
- Verdict unchanged: ≥ 10 points more decisions holding a true winner than the comparison arm, CI excluding 0
  (cluster bootstrap over the 10 surveys).

## Step 2 pre-registration (2026-11-10, before running): a large space with a market gap

User, 2026-11-09/10: 20 candidates is too small a space; with 1,000 SKUs and 10 slots, finding a winner is harder.
Free version (no new fits, local CPU).

- Fits: the showcase (N = 1,000) and the 10 Step 1 fits (N = 100 / 200).
- Candidates: every brand x flavor x pack at prices $1.49-2.99 in 5-cent steps: 5 x 4 x 2 x 31 = 1,240.
- Arm value: profit per shopper = (price - unit cost) x stand-alone conversion. Unit costs assumed $1.00 (250ml),
  $1.40 (500ml) so price has an interior best (else the cheapest always wins).
- Controls: the 3 shelf products (at shelf price) with the highest fitted profit per shopper.
- Market gap: market conversion = Phi(Phi^-1(survey conversion) + g_brand + g_flavor + g_pack), g ~ N(0, tau^2) per
  level, tau = 0.05, 0.10, 0.20. Truth: the survey truth plus one gap draw per world, 200 worlds per fit. The draws
  used to choose include the gap prior at the same tau (the screen's "how far can the market differ" setting);
  gap-free arms show what ignoring it does.
- Draws: 2,000 parameter draws (ours), 100 HB draws x 20 gap draws (HB).
- Arms, k = 5 and 10: top k by point estimate (survey, no gap); top k one per brand x flavor (practitioner's
  diversity rule); top k by own chance of beating the control; greedy add + swap on batch EI (gap-aware); on batch
  PI (gap-aware); batch EI without the gap; HB top k by point; HB batch EI (gap-aware).
- Score per world: the batch holds a market winner (beats the control's market profit); best market lift (cents per
  shopper); regret vs the world's best candidate.
- Verdict (as Step 1): a claim needs ≥ 10 points more worlds holding a winner than the comparison arm, CI excluding 0
  (cluster bootstrap over the 11 fits); best-lift gaps reported in cents with CIs. Comparisons: EI vs top k by point
  (sales line), EI vs the diversity rule (does a simple rule get it?), Chosŏn EI vs HB EI (model).

## Results

### Step 0 (2026-11-09, `t44.py` -> `out/step0.json`, `champ.py` -> `out/step0_champion.json`; 6 s, local)

One survey (the showcase fit). CIs are over the 200,000 true shoppers used for scoring only, not over surveys.

**Q1 recommend**: true take rate, points of regret against the true best slate.

| k | true best | Chosŏn set | Chosŏn top k | HB logit set | HB logit top k | set - top k (Chosŏn) | Chosŏn set - HB set |
|---|---|---|---|---|---|---|---|
| 3 | 82.8% | 0.14 | 0.50 | 0.50 | 0.50 | +0.36 [0.25, 0.46] | +0.36 [0.25, 0.46] |
| 4 | 85.6% | 0.25 | 1.46 | 0.18 | 1.46 | **+1.21 [1.12, 1.29]** | -0.08 [-0.15, 0.00] |
| 5 | 87.2% | 0.12 | 0.32 | 0.32 | 0.32 | +0.20 [0.11, 0.29] | +0.20 [0.11, 0.29] |
| 6 | 88.2% | 0.03 | 0.64 | 0.05 | 0.05 | **+0.61 [0.52, 0.71]** | +0.02 [-0.06, 0.10] |

- (a) shown: set beats top k by ≥ 0.5 points at 2 of 4 sizes (k = 4, 6). Top k carries more near-duplicates
  (k = 6: 6 same-flavor pairs vs 2; k = 4: 3 same-brand and 3 same-flavor pairs vs 1 and 1).
- (b) same as the standard method: HB logit's set search is within 0.5 points everywhere (Chosŏn +0.36 and +0.20 at
  k = 3 / 5, below the floor; tie at 4 / 6).
- Chosŏn's set is within 0.25 points of the true best at every size.

**Q2 test next**: decided by the point estimates at N = 1,000 (the T11 / T13 result again).

- Stand-alone conversions 38-68%; posterior SD 1.0-1.5 points; posterior correlation of conversions high everywhere
  (median 0.83 same brand, 0.81 same flavor, 0.68 neither: most uncertainty is shared, e.g. the none level).
- Median controls (30 decisions): 2-6 of 19 candidates in reach; the chance a batch holds a winner is 1.000 for many
  batches, so the joint pick is an arbitrary tie (lower true lift, 11.4 vs 13.9 points, purely tie-breaking). Every
  arm held a true winner in all 30.
- Champion controls (top 3 by fitted conversion): 0-1 candidates in reach; chances 0 or 1; joint and top k agree on
  whether a winner is in the batch every time. The fitted top 4 is the true top 4, in order.
- Design lesson: with saturated chances the objective needs a tie-break (expected best lift, i.e. batch expected
  improvement), and the candidates need to be close to the control for the question to be open.

### Step 1 (2026-11-09, `step1.py` -> `out/step1.json`; 10 CPU fits, 2.4-7.5 min each)

10 surveys x 8 controls x 2 deltas x 3 k = 480 decisions. Posterior SD of conversion 3.9-5.0 points at N = 100,
2.9-3.1 at N = 200 (vs 1.0-1.5 at N = 1,000).

| arm | holds a true winner | best true lift (pts) |
|---|---|---|
| batch PI (Chosŏn) | 87.5% | 7.0 |
| batch EI (Chosŏn) | 87.5% | 8.9 |
| top k by own chance | 87.5% | 8.6 |
| top k by point | 87.5% | 9.3 |
| HB logit batch PI | 87.3% | 6.5 |
| HB logit top k by point | 87.5% | 9.3 |

- **KILL for both test-next claims.** PI vs top k: 0.0 points [0.0, 0.0]; EI vs top k: 0.0 [0.0, 0.0]; Chosŏn PI vs
  HB PI +0.2 [0.0, +0.6]. Every arm catches a true winner whenever one exists (champion controls: 66.7% for all
  arms = the decisions where a winner exists; median controls: 100%).
- Why: the showcase's candidates are spread out with one ordering (the fitted top 4 is the true top 4 even at
  N = 100-200), and most posterior uncertainty is shared by all products (correlation 0.7-0.8, largely the none
  level), which moves every arm together and never reorders them. Batch diversification only pays when several
  candidates sit near the bar with uncertainty that differs by cluster; this world has none.
- PI picks batches that clear the bar for certain but with less lift (7.0 vs 9.3 points): it ignores magnitude, as
  theory says. EI tracks top k. For the screen, show EI (expected best lift) and PI as a readout, not PI as the goal.
- Not tested: uncertainty that differs by cluster, e.g. the survey-to-market gap shared by brand / flavor / pack
  (Step 2 idea, parked in conjoint docs/BACKLOG.md).

### Step 2 (2026-11-10, `step2.py` -> `out/step2.json`; 2 min, local)

11 fits x 3 controls x 200 market worlds per tau and k. Closed-form conversions checked against the simulator
(identical to 4 decimals). Lift and regret in cents of profit per shopper over the control; mean best lift across
arms ~20-37 cents.

| tau, k | top k by point | diversity rule | batch EI | EI, no gap | batch PI | HB top k | HB batch EI |
|---|---|---|---|---|---|---|---|
| 0.05, 5 | 19.7 (reg 1.3) | 20.3 (0.7) | 20.6 (0.4) | 20.6 (0.4) | 7.2 (13.8) | 15.1 (5.9) | 15.6 (5.3) |
| 0.05, 10 | 20.5 (0.5) | 20.3 (0.7) | 20.8 (0.1) | 20.7 (0.2) | 7.2 (13.8) | 17.6 (3.4) | 16.8 (4.2) |
| 0.10, 5 | 20.2 (5.2) | 23.0 (2.3) | 23.6 (1.7) | 22.1 (3.2) | 2.0 (23.4) | 15.2 (10.2) | 17.0 (8.4) |
| 0.10, 10 | 21.2 (4.2) | 23.3 (2.0) | 24.5 (0.8) | 22.9 (2.4) | 2.1 (23.3) | 17.7 (7.6) | 19.2 (6.2) |
| 0.20, 5 | 20.3 (19.9) | 30.3 (9.9) | 32.6 (7.6) | 25.6 (14.6) | 2.5 (37.8) | 14.8 (25.5) | 25.7 (14.5) |
| 0.20, 10 | 22.3 (18.0) | 32.5 (7.7) | 36.5 (3.7) | 28.0 (12.2) | 3.4 (36.9) | 17.4 (22.9) | 29.6 (10.6) |

Best market lift, cents (regret vs the world's best candidate in brackets).

- **Pre-registered verdict (holds a winner, ≥ 10 points): not met at any tau.** Most worlds have many winners
  (price variants beat a shelf control easily), so every arm holds one 91-100% of the time. Largest gap: EI vs top k
  +7.6 points [5.9, 9.8] at tau 0.20, k = 5.
- **Best lift (reported, not gated) is where the large space shows.** EI vs top k by point: +0.9c [0.2, 2.1] and
  +0.4c at tau 0.05; +3.5c [2.7, 4.6] and +3.3c [2.9, 3.6] at tau 0.10; +12.3c [11.0, 13.9] and +14.3c [12.8, 15.5]
  at tau 0.20 (regret 18-20c -> 4-8c). The top k by point is the same drink at 5-10 prices (1.0-1.2 brand x flavor
  combinations): the near-duplicate failure, literally.
- **A simple diversity rule (one per brand x flavor) gets most of it.** EI vs the rule: +0.3c [-0.05, 0.7] at tau
  0.05, +0.6-1.2c at 0.10, +2.3c [1.2, 3.4] and +4.0c [2.9, 5.2] at 0.20. The rule closes 70-80% of top k's gap.
- **Counting the market gap matters when it is large:** EI with vs without the gap prior +0.0c at 0.05, +1.5-1.6c at
  0.10, +7.0-8.5c at 0.20.
- **Chosŏn vs HB logit (both EI, gap-aware): +5.0c [3.6, 6.1] to +6.9c [5.4, 8.5] at every tau.** Mostly the survey
  level, not the batch: HB's top k already trails ours by 3-6c. Caveat: the showcase truth is from our model family
  (variance-share probit), so this favors us by construction; T41's forecast-level result is the relevant evidence.
- **Batch PI is the wrong goal:** 2-7c of lift (regret 14-38c). It buys certain, tiny wins.
