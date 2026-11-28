# T62: menu probit with pick-one sections vs Sawtooth-style HB MBC (simulated burger chain)

Registered 2026-11-20 (approved by the user); run 2026-11-20. Tests M1-M3 and M10 of
`conjoint/docs/MARKETING_STRATEGY.md` "MBC". Model `conjoint/src/conjoint/mbc/sections.py`; script `t62.py`; results
`out.json`, `summary.json`.

**Result: yes on the two near-twin truths, a cost on the null.** On twin and twin + hungry the menu probit put a cut
or repriced main's buyers on its near-twins within about 2 points; HB MNL per section was 12-14 points off (IIA), and
its ranges held the truth 0 of 48 times against our 47 of 48. The dollar effect is real but small (cents per visit).
On the null (Sawtooth's own model is the truth) our fit found group shares that are not there (0.09-0.28) and was
about 5.5 points worse on diversion, with poor range coverage. Claims are about these truths and this menu only.

## The four checks (memory: test the edge metric)

1. **Edge claimed.** On a restaurant menu, the pick-one sections (mains, drinks) behave like a shelf: when an item
   is cut, its buyers go mostly to near-twins (another beef burger; diet cola to cola). A probit with error shares
   within each section's near-twin groups follows that; HB logit per section (Sawtooth's setup) spreads them in
   proportion to share (IIA within a section). The edge is the CBC one (T41, T60) inside a menu.
2. **Metric.** Diversion of a cut main's buyers to its own group (beef / chicken / other): absolute error in points
   against the truth, 95% CI. Business readouts on the same cuts: change in fries attach, drink attach and average
   check per visit ($), absolute error.
3. **Data contains it.** Simulated, known truth. Near-twin groups in mains and drinks; add-ons linked to the mains
   through tastes and the occasion.
4. **Why not known.** The mains are one section of several, and buyers who stay in the restaurant still buy fries
   and a drink either way; the diversion edge may not move attach or check size beyond noise. T33 found add-on
   attach a tie against serial cross-effects. Whether the section edge survives into dollars is open.

## The chain (made up, modelled on US burger chains, about 4,000 locations)

| section | rule | items (3 price levels each, varied per menu) |
|---|---|---|
| Mains | pick one or none | beef: Classic burger, Cheeseburger, Double cheeseburger, Bacon double; chicken: Crispy chicken sandwich, Spicy chicken sandwich, Grilled chicken sandwich, 10-pc nuggets; other: Fish sandwich, Veggie burger |
| Sides | pick any | Fries, Onion rings, Side salad, Apple slices |
| Drinks | pick one or none | cola group: Cola, Diet cola; other: Lemon-lime, Iced tea, Shake |
| Dessert | pick any | Cookie, Sundae |

Prices modelled on public menus (rough is fine: the truth is ours). 1,000 respondents, 10 menus each plus 2
holdout menus, "a lunch visit" framing. Meal deals (combo = main + fries + drink at one price) are out of this test
(a combo needs a bundle rule across sections; later).

## Truths (3 seeds each)

Person tastes: two factors (indulgent: beef, fries, shake, rings; health: salad, grilled chicken, apple slices, diet
cola, veggie burger, against fries, shake, sundae) plus an item part (sd 0.6); price slopes per section with spread
0.4. **"With a meal"** (all truths, added 2026-11-20 after the tiny check showed attach could not move without it):
sides +1.0, drinks +0.7, desserts +0.5 in utility once a main is bought, so people who walk out buy no fries. That is
a dependence on the choice itself, the serial model's form. Errors not in probit's form:

| truth | errors |
|---|---|
| null (logit's home) | Gumbel, independent: exactly HB-MNL per section + binary logits |
| twin | Gumbel + a t (3 df) shock shared within each near-twin group (beef, chicken, cola), variance = the Gumbel's |
| twin_hungry | twin + a "hungry" occasion shock shared across sections (bigger orders on some visits) |

## Arms

1. **Incumbent (Sawtooth's setup):** HB MNL for each pick-one section with its own none (all the section's log prices);
   HB binary logit per add-on on its own log price plus the picks of earlier sections ([any main, beef, chicken] and
   any drink; serial cross-effects, Orme 2010); drinks condition on the main the same way. Alternative-specific own
   price slopes. The product's `fit_hb`, 20,000 iterations (10,000 per add-on). Readout: share of preference over
   100 kept draws x respondents, chained through the conditioning states.
2. **Chosŏn menu probit (`mbc/sections.py`):** one latent utility per item; pick-one sections as multinomial probit
   with an error share on the declared near-twin groups; add-ons as binary probits; an occasion share across all
   items; a "bought a main" term on sides, drinks and desserts (`after`, the serial model's dependence; the main is
   observed, so each menu is still one orthant); per-menu likelihood (cbc/mnp's GHK, 128 points), CPU. Taste spread on the price
   slopes; an item intercept's spread is not identified apart from the item error share in a one-visit likelihood
   and is folded into it (one-visit outputs depend on the total only; the panel version is M9's).
3. **Same without group shares** (isolates the shares).

Readout: 200,000 simulated customers per fit, the same draws for every scenario.

## Criteria (per truth, 4 cut mains x 3 seeds, 95% t-interval)

- **Edge** on twin / twin_hungry if probit - incumbent in diversion error < 0 with the CI excluding 0 (M1).
- **Price (M3):** +20% on each of the same 4 mains: where the lost buyers go, absolute error, same comparison.
- **Ranges (M10):** coverage of the truth by each arm's 95% ranges on diversion, attach and check (probit: sandwich
  + parameter draws; HB: posterior draws), over all cuts and seeds.
- **Dollars:** the same comparison on average check per visit after the cut; reported whatever the sign.
- **Null:** probit not worse than the incumbent (report the gap; a cost is a result, as in T60).
- Claims about these truths and this menu only.

## Build

Done 2026-11-20 (model, fit, simulator: cut an item, prices, check per visit; `tests/mbc/test_sections.py`: arrays,
recovery at N = 400 within wiring tolerance, cut-item diversion). Not yet: upload format (`section`, `pick`,
`group` columns), API and screens, ranges (sandwich), the panel likelihood. Incumbent arm in the test script only.

## Cost

Timed on the box first (2026-11-20): one likelihood evaluation at full size (1,000 x 10, 128 points) takes 6.4 s on
2 cores. A single timing container (twin, seed 1, probit) took 2,514 s, above the 3,000 s timeout's margin, so the
timeout was raised to 4,500 s before the full run. 27 containers: 18 probit (8 cores, 16 GB), 9 HB (4 cores, 8 GB).
Maximum: probit 18 x (8 x 4,500 x $0.0000131 + 16 x 4,500 x $0.00000222) and HB 9 x (4 x 4,500 x $0.0000131 +
8 x 4,500 x $0.00000222), **about $13.60**; enforcement: the container timeout, no retries. Actual: about $5.10
(probit fits 1,090-3,300 s, HB 120-240 s; estimated from fit seconds, memory billed at the request).

## Results (2026-11-20)

Per truth: 3 surveys x 4 cut mains = 12 cases; absolute error in points, mean [95% t-interval]. Diversion = share of
the lost buyers who go to the cut main's own group.

**Cut a main: diversion to its group**

| truth | true | probit | no shares | HB | probit - HB | probit - no shares |
|---|---|---|---|---|---|---|
| null | 38.0 | 6.5 [3.8, 9.3] | 3.7 [2.4, 4.9] | 1.1 [0.7, 1.5] | +5.5 [+2.9, +8.1] | +2.9 [-0.5, +6.2] |
| twin | 49.7 | 1.9 [0.9, 2.8] | 15.4 [14.5, 16.2] | 13.8 [13.2, 14.3] | -11.9 [-13.3, -10.5] | -13.5 [-15.1, -11.9] |
| twin_hungry | 49.3 | 2.1 [1.2, 3.0] | 15.4 [14.6, 16.3] | 14.2 [13.6, 14.8] | -12.0 [-13.2, -10.9] | -13.3 [-14.7, -12.0] |

**Raise a main 20% (M3): diversion of the lost buyers to its group**

| truth | true | probit | no shares | HB | probit - HB |
|---|---|---|---|---|---|
| null | 37.4 | 6.2 [3.8, 8.6] | 2.7 [1.6, 3.7] | 0.9 [0.4, 1.5] | +5.2 [+2.9, +7.6] |
| twin | 48.4 | 2.0 [1.2, 2.9] | 13.5 [12.7, 14.3] | 12.3 [11.9, 12.8] | -10.3 [-11.4, -9.3] |
| twin_hungry | 48.0 | 2.3 [1.5, 3.1] | 13.7 [12.9, 14.5] | 12.8 [12.2, 13.4] | -10.5 [-11.3, -9.7] |

**Dollars and attach after a cut (M2).** The true effects are small: average check per visit falls about 5-6 cents,
fries attach about 0.2 points, drink attach under 0.1.

| truth | metric | true | probit | HB | probit - HB |
|---|---|---|---|---|---|
| null | check (cents) | -5.5 | 0.8 [0.5, 1.1] | 0.8 [0.2, 1.4] | -0.0 [-0.6, +0.6] |
| twin | check (cents) | -5.1 | 0.6 [0.3, 0.8] | 1.3 [0.9, 1.7] | -0.7 [-1.2, -0.2] |
| twin_hungry | check (cents) | -5.7 | 0.7 [0.5, 1.0] | 3.9 [3.2, 4.5] | -3.1 [-3.9, -2.4] |
| null | fries attach (pts) | -0.18 | 0.02 [0.01, 0.02] | 0.13 [0.08, 0.18] | -0.11 [-0.16, -0.06] |
| twin | fries attach (pts) | -0.17 | 0.01 [0.01, 0.02] | 0.10 [0.06, 0.14] | -0.09 [-0.13, -0.05] |
| twin_hungry | fries attach (pts) | -0.19 | 0.02 [0.01, 0.02] | 0.20 [0.14, 0.25] | -0.18 [-0.24, -0.12] |

On twin + hungry HB (and our fit without the occasion share) roughly doubles the loss in check and attach: a shared
"hungry" shock makes the people who lose their main the bigger orderers, which neither captures.

**Ranges (M10): truth inside the 95% range, of 12 per row**

| truth | metric | probit | no shares | HB |
|---|---|---|---|---|
| null | cut diversion | 3 | 1 | 9 |
| null | price diversion | 4 | 5 | 11 |
| twin | cut / price diversion | 11 / 12 | 0 / 0 | 0 / 0 |
| twin_hungry | cut / price diversion | 12 / 12 | 0 / 0 | 0 / 0 |
| twin_hungry | check / fries | 10 / 11 | 0 / 0 | 1 / 4 |

Five probit ranges came back undefined (null seed 2: cuts 2 and 7, cut and price; twin seed 2: cut 7 cut), because
a parameter draw put a main's share at zero and diversion divides by its loss. They are counted as misses above; the
twin 11 of 12 is that case. Fix: drop undefined draws (`nanpercentile`) in the readout.

**Error shares found** (group / occasion / item): null 0.09-0.28 / 0 / rest (true group share 0); twin
0.26-0.36 / 0 / rest; twin_hungry 0.19-0.29 / 0.14-0.15 / rest. The occasion share is found only where it exists.

**What the null cost means.** With no near-twin structure in the truth, the fit still assigned a group share up to
0.28 and its ranges were too narrow (7 of 24). This is the same direction as T60's null cost (+1.3 pts) but larger.
A product fix to test: a check that the group share is distinguishable from zero (e.g. held-out likelihood with and
without shares) before the shared-error readout is used, as T59 did on real data.

## T62b: fit both, pick by held-out menus (registered 2026-11-20, approved by the user)

Question: T62's probit wins on near-twin truths and loses on the null. Can a study fit all three arms and pick
the one that predicts held-out menus best, so the pick is the probit on twin truths and HB on the null?

- Same truths, seeds, menu and arms; each respondent answers 12 menus, 10 fitted, 2 held out (new random prices).
  The training data differ from T62's (the price draws change with 12 menus), so all 27 containers rerun.
- Score: log-likelihood of each held-out menu's full outcome at the population level for every arm (probit: the
  per-menu likelihood at the fitted theta; HB: each section's chained probability averaged over kept draws x
  respondents, the readout's population). HB with each respondent's own draws (Sawtooth's usual holdout) is
  reported beside it, not used for the pick, since the probit fit has no person-level part.
- Rule: per survey, the arm with the highest total held-out log-likelihood.
- Pass: picks the probit on twin and twin_hungry and HB (or no worse than HB on diversion) on the null; reported as
  picks per truth and the picked arm's error minus HB's and minus the probit's (4 cuts x 3 seeds, 95% CI). Also
  the per-respondent held-out difference, probit - HB, with its CI per survey (how clearly the rule separates).
- Ranges now drop undefined draws (nanpercentile); fitted theta saved.
- Cost: probit timeout 4,200 s, HB 1,200 s. Maximum 18 x (8 x 4,200 x $0.0000131 + 16 x 4,200 x $0.00000222) +
  9 x (4 x 1,200 x $0.0000131 + 8 x 1,200 x $0.00000222) = **about $11.40**; enforcement: the container timeout,
  no retries. Expected about $5. Wiring checked locally at tiny sizes (`tiny_b`, 2026-11-20).

### T62b results (2026-11-20): fails on twin; held-out menus cannot see the near-twin edge

All 27 containers finished. Actual cost about $6.90 (estimated from fit seconds). The longest probit fit took
4,126 s, 74 s under its 4,200 s timeout.

| truth | picks (of 3) | picked - HB, cut diversion | picked - probit, cut diversion | probit - HB held-out ll per respondent |
|---|---|---|---|---|
| null | HB 3 | 0 (picked HB) | -3.5 [-5.1, -1.8] | about -0.01 (CI touches 0) on each survey |
| twin | HB 2, no shares 1 | +0.8 [-0.0, +1.6] | +8.9 [+7.0, +10.8] | about 0.00 [-0.01, +0.01] on each survey |
| twin_hungry | probit 3 | -8.6 [-9.8, -7.4] | 0 (picked probit) | +0.05 to +0.07, CI excludes 0 on each |

Cut-diversion errors in this run (pts): null probit 4.1, no shares 3.5, HB 0.6; twin probit 4.9, no shares 15.0,
HB 13.0; twin_hungry probit 4.8, no shares 15.2, HB 13.4. So the edge in T62 reappears (twin: probit 8 points
closer than HB), but the rule does not find it.

**Why.** On twin the three arms predict 2,000 held-out menus almost equally (totals within 5 log-likelihood units
of about 14,800). With every item on every menu and only prices varying by +/-20%, the near-twin share barely
changes the probability of a menu's outcome; it shows when an item is missing, which these menus never have.
Diversion after a cut is a question the held-out menus do not ask. twin_hungry is picked correctly because the
occasion shock (bigger orders across sections) changes the joint outcome of every menu (shares add 35-59 held-out
log-likelihood units).

**Not registered, seen afterwards (candidate for a later test).** The *training* likelihood gain from adding the
shares, probit - no shares: null 0.7, 0.7, 2.0; twin 17.8, 4.3, 6.6; twin_hungry 220-279. A likelihood-ratio test
of the group share at 5% (2 x gain > 2.71) would flag twin 3 of 3 and null 1 of 3 (seed 3). It tells whether the
shares are there, not whether HB is closer; on the null the no-shares probit was also worse than HB. Two designs
to test next: (1) held-out or fitted menus with items missing (sold-out tasks, as in T61), so held-out scores
measure diversion directly; (2) the nested test of the shares as the pick rule. 3 seeds per truth; claims are
about these truths and this menu only.

## T62c: the same comparison with the probit following each person (registered 2026-11-20, approved by the user)

**Why.** T62's probit scored each menu as if a new person answered it (per-menu likelihood, CPU), so a lasting taste
(this person likes beef) could not be held as the person's and was folded into per-visit noise. HB follows each
respondent across their menus. That handicap was not flagged when T62 was registered. Reading of T62 (untested):
on the null, the no-shares probit was 3.7 points off against HB's 1.1 for that reason, and the spurious group
share (0.09-0.28) is a lasting beef taste misread as near-twin pull. The panel form (one orthant per respondent,
Genz order) is the CBC model of record and beat the nested simulated likelihood in T18 (240 dims, M = 1k); a menu
respondent here is 10 menus x 21 comparisons = 210 dims.

**Question.** With the probit following each person, is the null cost gone, and does the near-twin edge hold?

**Same as T62:** chain, truths, seeds and surveys (regenerated from the seeds, the same 10 menus), readouts
(diversion after a cut and a +20% price, check, attach, ranges). HB and the truth readouts are taken from T62's
`out.json` (same surveys), not refitted; T62's per-menu probit is shown for reference.

**Arms (new).**
1. **Panel probit:** `mbc/sections.py` with the panel likelihood (one orthant per respondent over all 10 menus,
   M = 1,024 Sobol points, Genz order), full taste covariance over all 28 parameters (21 item intercepts, 4 section price
   slopes, the "bought a main" terms; HB estimates a full covariance too, and the truth's 2-factor form is not
   built in), group and occasion shares per visit. Fit on one H100: float32 L-BFGS, then float64 Newton finish,
   curvature and sandwich ranges (the CBC GPU recipe, `cbc/run.py`). The simulator draws each customer's taste
   from the full covariance plus a fresh visit error.
2. **Panel probit without shares.**

**Criteria (per truth, 4 cut mains x 3 seeds, 95% t-interval).**
- **Null:** panel probit - HB on cut diversion error not above 0 (upper CI bound below 0 is a win, a CI containing
  0 is "no cost"); panel without shares - HB reported; the fitted group share reported (does it fall from
  0.09-0.28 toward 0?).
- **twin, twin_hungry:** panel probit - HB < 0 with the CI excluding 0 (the T62 edge holds).
- **Reported:** price diversion, check, attach; range coverage per arm; fit seconds; the training likelihood-ratio
  test of the shares per survey (panel - panel without shares, 2 x gain > 2.71 flags them).
- **If the null cost persists,** the missing person tastes were not its cause and the near-twin part is.
- Claims about these truths and this menu only.

**Cost.** Two steps, each with its maximum enforced by the container timeout, no retries. H100 $0.001097/s plus the
container's CPU and memory (4 cores, 32 GB: $0.000124/s), about $4.40/h.
1. Timing: one container (null, seed 1, panel probit), timeout 1,800 s: **maximum about $2.20**.
2. Full run: the other 17 containers (3 truths x 3 seeds x 2 arms), timeout set from step 1; the maximum is stated
   to the user before launch.

**Timing result (2026-11-20).** The timing container hit its 1,800 s timeout (cost about $2.20, nothing saved). From
its log: float32 fit 1,036 evaluations in 629 s (0.6 s each, 436 free parameters: 28 means, 406 taste covariance entries, 2 shares); float64 curvature plus Newton
finish (+13.5 nats, 58 evaluations) done at 1,302 s; it stopped in the second curvature pass (after the finish
moved theta), about 650 s more, then ranges and readout. Estimated about 2,200 s per container. Full run: all 18
containers (the timing one included), timeout 3,300 s: maximum 18 x 3,300 x $0.001221 = **about $72.50**;
expected about $50.

**Scoped down (user, 2026-11-20): $72.50 too much before knowing there is value.** Step 1: null seed 1, panel arm
only, points only (no ranges, no curvature; float64 finish by 150 L-BFGS iterations), timeout 1,200 s, maximum
about $1.50. Step 2 (null seeds 2-3, twin seed 1) only if step 1 looks promising.

**Step 1 result (2026-11-20): worse, not better; step 2 not run.** 845 s, about $1.10 (`out_c_quick_null_1.json`).
The fit was still moving (float64 finish hit its 150-iteration limit; +13 nats), so this is one survey and an
unfinished fit. Same survey, cut diversion error (pts), cuts 1 / 2 / 4 / 7: panel 18.2 / 17.2 / 19.8 / 18.2;
T62 per-menu probit 7.5 / 7.0 / 9.2 / 9.3; per-menu without shares 4.5 / 5.3 / 2.7 / 3.2; HB 0.6 / 1.9 / 0.3 / 0.9.
Price diversion the same pattern (panel 15-18). Group share 0.44 (per-menu 0.25; truth 0). The panel fit did learn
the lasting beef taste (taste correlation within beef 0.62-0.76; truth 0.5) and still put a per-visit group share
on top of it. So on this survey the spurious share is not lasting taste misread; the T62 reading is not supported.
Likelier: with every item on every menu the group share is barely identified (T62b: the per-menu fit's share
added 0.7 nats on this survey), so its value is set by little information and the diversion readout, which
depends on it heavily, is extrapolation.

**T62c small tests (registered 2026-11-20, approved by the user; `t62c_small.py`).** Step 1 is one survey and an
unfinished fit, so it does not show that the probit invents near-twins; theory says a correctly specified
probit should put the share near 0 as data grows. Possible causes of a nonzero share: (1) the fit was not
finished; (2) with every item on every menu the share is weakly identified (noise, not bias); (3) the null's
Gumbel errors are not normal (misspecification). Cheapest first:
- **A** (cause 1): finish step 1's fit in float64 from its estimate (H100, 1,200 s cap), logging the share; and the
  same model without shares (likelihood comparison). Maximum 2 x 1,200 s x $0.001221 = about $2.90.
- **B** (bug or cause 2): mains only, the probit's own world (normal errors, no group, no tastes), N = 1,000 x 10,
  3 seeds, per-menu fit with group and occasion shares, sandwich CIs on the shares. Expect about 0 with a CI
  covering 0. Modal CPU, maximum 3 x 900 s x $0.0000702 = about $0.20. (Wiring check on the box, N = 200 x 5, M = 64:
  group share 0.54, so weak identification is plausible already.)
- Later if needed: C (B with Gumbel errors: cause 3), D (C plus the beef taste factor, per-menu and panel), E (B-D
  at N = 300 and 1,200: a share that shrinks with N is noise, one that holds is bias).

**Small tests, results (2026-11-20; `out_c_b.json`, `out_c_a.json`).**
- **B** (about $0.05): group share 0.03 [0.00, 0.40], 0.00 (at bound), 0.00 [0.00, 0.00] on seeds 1-3: no invented
  near-twins in the probit's own world, but a wide range on seed 1. The occasion share (truth 0) came out 0.39
  [0.05, 0.88], 0.00, 0.57 [0.14, 0.92]: in one section it is barely identified apart from the mains' level.
- **A** (about $2.50): finished from step 1's estimate, the fit converged (gradient test, 3 order rounds, 815 s)
  with the group share at 0.46 and cut diversion errors 18.7 / 17.9 / 20.5 / 19.3: an unfinished fit was not the
  cause. The no-shares fit hit the 1,200 s cap; from its log it had levelled off at LL -71,452.8 against -71,424.2
  with shares: about 29 nats in favour of the share (2 x 29 = 57, far past 2.71), where the per-menu fit's share
  gained 0.7. So in the panel the simulated likelihood clearly prefers a near-twin share on data that has none.
  Two candidates: (4, new) GHK simulation bias at d = 210 with M = 1,024 (T18 measured 0.08-0.29 nats per
  respondent at d = 240 and M = 1k, i.e. up to hundreds of nats over 1,000 respondents; a share that changes that
  bias by 0.03 per respondent would explain 29 nats); (3) Gumbel errors in the truth.
- **R, re-scoring (about $0.10; `out_c_r.json`): not a likelihood artifact.** A's fitted estimate (group 0.46) and the
  same estimate with the group share moved to 0.2 and to 0 (other parameters fixed), scored at M = 1,024 (4
  seeds), 16,384 (2) and 65,536 (1). LL at the fit: -71,435 to -71,455 at 1k, -71,408 / -71,416 at 16k, -71,407 at
  64k (GHK at 1k biased low by about 30 nats in total, 0.03 per respondent, as in T18). Fitted minus group 0:
  192-202 at 1k, 177-178 at 16k, 176 at 64k; fitted minus group 0.2: 71-75, 62-64, 62. The bias shifts the share's
  advantage by about 17 nats of 176; 16k and 64k agree to 1 nat. The panel likelihood is computed accurately enough
  and genuinely prefers the share on this survey (not refitted at the moved points, so 176 overstates the refit gap).
- **C, Gumbel errors, mains only (about $0.05; `out_c_c.json`):** group share 0.02 [0.00, 0.93], 0.23 [0.09, 0.48],
  0.00 (at bound) on seeds 1-3; under normal errors (B) 0.03, 0.00, 0.00. One of three Gumbel surveys gives a share
  whose range excludes 0: the logit-shaped errors may give the probit a nonzero best-fitting share
  (misspecification), which a larger N would separate from noise (E).
- **E, Gumbel errors at larger N (about $1.10; `out_c_e.json`):** C's world at 4,000 people: group share 0.08 [0.02,
  0.25] and 0.14 [0.07, 0.27] (seeds 1, 2); both ranges exclude 0 (truth 0). The 16,000-person fits hit the 2,400 s
  cap (no result). The share narrows with N but does not head to 0 as noise would: a best-fitting share of roughly
  0.1 under logit-shaped errors (misspecification), on this truth.
- **D, lasting tastes, Gumbel vs normal on the same customers (about $0.50; `out_c_d.json`):** mains only, T62's
  tastes, 1,000 people x 10 menus. Group share and cut-1 diversion error (fit minus truth, absolute):

  | fit | noise | group share | cut-1 diversion error |
  |---|---|---|---|
  | per menu, seed 1 | Gumbel | 0.28 [0.12, 0.53] | +0.09 |
  | per menu, seed 2 | Gumbel | 0.19 [0.00, 0.43] (occasion 0.24) | +0.07 |
  | per menu, seed 1 | normal | 0.14 [0.05, 0.36] | +0.02 |
  | per menu, seed 2 | normal | 0.03 [0.00, 0.77] | -0.03 |
  | per person, seed 1 | Gumbel | 0.42 [0.21, 0.66] | +0.17 |
  | per person, seed 1 | normal | 0.10 [0.02, 0.38] | +0.05 |

  The other cuts move the same way. The noise shape is the only difference within each pair: Gumbel noise raises
  the share and the diversion error in both fits, and following each person amplifies it (0.42 vs 0.28; error
  +0.17 vs +0.09), as in the full menu (A: 0.46, errors 18-20 points). Under normal noise the per-person fit is
  close (+0.05, one seed). On this truth, the near-twin share on the null is mostly the probit's answer to
  logit-shaped noise, and the per-person likelihood, by using more information, fits that misspecification harder.

**Estimated noise spread, registration (2026-11-20; `out_c_dm.json`, $2.40 maximum by timeouts).** D's customers
refitted with a random noise spread (a scale mixture of normals; `mbc/sections.py` `mix`): each visit, every
alternative's noise is multiplied by exp(s_shared z + s_item z_j - (s_shared^2 + s_item^2)), so the variance stays the
same on average. s_shared alone: multivariate t-like; s_item alone: heavy-tailed per item, logistic-like near 0.5;
both 0: the plain probit. Given the spreads each menu (or person) is still one Gaussian orthant; 16 spread draws per
visit each take 1/16 of the GHK points. Checked: at s = 0 the likelihood equals the plain probit's exactly (same GHK
points), per menu and per person. Success: on Gumbel customers the false group share falls toward 0 and the cut
diversion error toward the normal-noise level, with s_item well above 0; on normal customers s near 0 and no loss.

**Estimated noise spread, result (about $0.90).** Both spreads went to 0 or near it in all six fits (largest:
shared 0.06 [-0.13, 0.25], per menu, Gumbel seed 1), and nothing else moved: group share 0.27 / 0.19 per menu and 0.39
[0.17, 0.65] per person on Gumbel customers (0.28 / 0.19 / 0.42 without the spread), cut diversion errors +0.07 to
+0.17 as before; LL gains under 3 nats. Not yet known which of two it is: (a) the spread does not capture what
separates Gumbel from normal noise here (Gumbel is skewed; a scale mixture is symmetric), or (b) the simulated
likelihood is biased against the spread (16 spread draws per menu or per person, 1/16 of the GHK points each: more
simulation noise when the spread is above 0, which the log turns into a penalty, worst per person over 10 visits).
A recovery test (data from the probit with a known spread) separates them.

**Spread recovery (about $0.25; `out_c_rec.json`): the estimator fails.** Probit customers with a known per-item
spread 0.5 (shared 0), mains only, 1,000 x 10, per-menu fit: item spread 0.02 [-0.02, 0.06] and 0.00 (seeds 1, 2);
normal controls 0.01 and 0.00. The 4x-draws refit hit its 1,200 s cap. Box check (200 x 10 of the same customers,
other parameters at the plain fit): LL(spread 0.5) - LL(0) = -62 nats with 16 spread draws x 32 points, -24 with 128
x 16, -17 with 512 x 16. The penalty shrinks as draws grow: simulation bias against the spread, as suspected, so the
D result above says nothing about the idea. Fix: draw the spread inside each GHK path (one spread draw per point),
which costs a Cholesky per point instead of per menu.

**Spread, per-path estimator (box checks, $0).** One spread draw per GHK path: the LL ranking of spreads no longer
moves with the draws (0.25 vs 0: -67.7 at M = 256, 1,024, 2,048), gradients match finite differences, and the
likelihood's choice probabilities match the simulator's to 0.001. But on this menu (mains, every item 7-15%) a
per-item spread of 0.5 moves each choice probability by at most 0.2 points, and a 150-person refit gained 0.2 nats
with it: the spread is barely identified here, so it cannot be what bends the group share. Not run: the H100
recovery ($1.95 maximum).

**Other tests with logit-noise truths (2026-11-20, reading existing write-ups and outputs).** A false near-twin /
substitution share under Gumbel errors:
- T60 (MaxDiff, null): twin share 0.17, 0.05, 0.05; diversion to the twin +1.9 points; probit worse than HB by 1.3
  [0.5, 2.0]. The same pattern, smaller.
- T15 (S0, mixed logit): brand 0.05, flavor 0.07, pack 0.003 (0.12 off the SKU's own term); decisions tied or
  slightly better. Small.
- T52 (s0, HB logit's own model): cannibalization error 2.9 vs HB's 2.4, +0.5 [-0.7, +1.7]; right calls -4.4 [-8.8,
  -0.6]. Fitted shares not saved, so not known whether a false share is behind it.
- T31 (mixed-logit truth): fitted with iid errors (no shares), so not informative; T5 / T20 G0: shares not reported,
  no decision cost; T17: stopped before its no-invented-similarity guard; T37: logit models only.

**Correction: the null is not free of beef correlation (2026-11-20).** T62's lasting tastes load an "indulgent"
factor 0.6 on all four beef burgers, i.e. exactly the beef group: in every truth, the null included, beef burgers are
substitutes for each person through lasting taste (no visit shocks). A per-menu fit can only express that as the
group share; its right value there is about 0.15 (0.36 shared of about 2.4 per beef item), and the normal-noise
per-menu fit's 0.14 is right, not invented. The per-person fit should put it in tastes and leave the group share near
0; it gave 0.10 (normal) and 0.42-0.46 (Gumbel). Lead suspect: the full taste Cholesky (P x P) is costly to fit and
the one-parameter group share is the cheap route. Gumbel noise is a smaller separate effect (about 0.1 on the share).

**Taste structure, registration ($2.20 maximum, `out_c_t.json`).** D's customers, per person, seed 1, Gumbel and
normal: tastes held at the truth (2 factors) and tastes estimated as 2 factors (`mnp` taste "factor", 45 parameters
in all instead of 79). If the group share falls to about 0 and the cut diversion is right with tastes at the truth, the full
Cholesky is the cause; the factor arm says whether a factor taste model is the fix.

**Taste structure, result (about $0.90).** Per person, seed 1; cut diversion error = fit minus truth, 4 cuts:

| tastes | noise | group share | occasion | cut diversion errors | LL |
|---|---|---|---|---|---|
| held at truth | Gumbel | 0.05 [0.01, 0.19] | 0.00 | +0.01 to +0.02 | -22,357.0 |
| held at truth | normal | 0.00 | 0.04 | -0.005 to +0.002 | -21,169.5 |
| 2 factors, estimated | normal | 0.01 [0.00, 1.00] | 0.00 | -0.001 to +0.012 | -21,155.9 |
| 2 factors, estimated | Gumbel | 0.00 | 1.00 (degenerate; not converged, 409 s) | +0.15 to +0.17 | -22,301.9 |
| full Cholesky (D) | Gumbel | 0.42 | 0.00 | +0.15 to +0.17 | -22,292.9 |
| full Cholesky (D) | normal | 0.10 | 0.00 | +0.05 | -21,138.5 |

With the right tastes the problem is gone on both noises. On normal customers, estimated factor tastes recover the
structure (beef taste covariance 0.44, truth 0.36) and the diversion, better than the full Cholesky (+0.05). On Gumbel
customers the estimated fits leave the truth's structure for a wrong one that the per-person likelihood scores 55-64
nats higher (2 x 55 = 110 on 32 extra parameters): the near-twin share (full Cholesky) or an occasion share of 1
(factors), both overstating diversion by 15-17 points. So the taste parameterization explains the normal-noise gap
(0.10, +0.05) and Gumbel noise drives the large one: the per-person probit is far more sensitive to the noise shape
than the per-menu fit (+0.07 to +0.09). The earlier correction overstated the taste explanation.

**Gumbel-shaped item noise (built 2026-11-20; `mbc/sections.py` noise "gumbel").** Each alternative's own noise is a
10-component normal mixture fitted to the standardized Gumbel (max CDF error 1e-4); group / occasion shocks and tastes
stay normal; each GHK path picks components, and given the picks the menu is a Gaussian orthant with shifted mean.
Per menu it is right: choice probabilities match the simulator to about 0.001, and with iid noise it reproduces the
logit formula to 0.001. Per person it is not usable as built (H100 timing, about $0.15): 13 s per evaluation at
1,000 x 10, M = 1,024 (normal: 0.14 s), and the simulated LL at the start values moves 1,440 nats between M = 256 and
1,024 (normal: 54). A path's weight multiplies 10 visits' probabilities under random component picks, so a few paths
dominate. The $4.40 run was not launched. Next: simulate the person (tastes drawn per path, each visit's probability
averaged over many noise draws given the tastes, then multiplied).

**No shares, per person (about $0.15; `out_c_ns.json`).** D's Gumbel customers, 2-factor tastes, iid probit noise (no
group / occasion share): cut diversion errors -0.011 to -0.026 (fit 0.38 / 0.39 / 0.33 / 0.35, truth 0.40 / 0.41 /
0.34 / 0.37), beef taste covariance 0.23 (truth 0.36), LL -22,305.1. With the two shares (factor tastes) the LL was
-22,301.9: 3.2 nats better, for an occasion share of 1 and errors of +0.15 to +0.17. The probit without covariance plus
person tastes gets this truth about right; the shares buy 3 nats and cost 15-19 points of diversion. On this design
(every main on every menu) the likelihood barely tells the structures apart, so a small misspecification picks
among them: the covariance is weakly identified (Keane 1992 on the MNP). BIC would drop the shares here (penalty
6.9 nats for 2 parameters at 1,000 people).

**Sold-out menus + BIC (about $0.50; `out_c_so.json`).** D's customers (same draws), 2-3 of 10 mains sold out at
random on each menu, per person, 2-factor tastes, seed 1:

| customers | shares | group share | cut diversion errors | LL |
|---|---|---|---|---|
| Gumbel | with | 0.16 [0.06, 0.39] (occasion 0.00) | +0.05 to +0.06 | -19,792.1 |
| Gumbel | without | - | -0.008 to -0.021 | -19,799.3 |
| normal | with | 0.00 | -0.007 to +0.011 | -18,989.9 |
| normal | without | - | -0.007 to +0.012 | -18,990.7 |

Sold-out menus cut the Gumbel error with shares from +0.15-0.17 (full menus) to +0.05-0.06 and remove the occasion
share; a group share of 0.16 remains. BIC (penalty ln 1,000 = 6.9 nats for the 2 shares): Gumbel gain 7.3, keeps the
shares (the wrong call, by 0.4 nats); normal gain 0.8, drops them (right). One seed. On normal customers both fits
are right with or without sold-out menus. Reading: weak identification (fixed in part by the design) and the noise
shape (a smaller residual) both contribute.

**Sold-out menus, seeds 2-4 (about $1.20; `out_c_so2.json`).** Same design. Gumbel customers with shares: group share
0.12 [0.00, 0.27], 0.00 [0.00, 0.21], 0.04 [0.00, 0.53] (seed 1: 0.16), cut diversion errors +0.04 to +0.06, -0.01 to
+0.01, +0.01 (seed 1: +0.05 to +0.06). Without shares: errors within +-0.02 on all four. Normal customers: errors
within +-0.03 with or without (seed 4 with shares hit its 100 s cap). BIC drops the shares in 6 of 7 pairs (gains
4.1, 1.9, 0.6 on Gumbel; -0.3, -0.7 on normal), keeping them only on seed 1 Gumbel (7.3 vs 6.9). Over the four
surveys, with sold-out menus: the false share is gone or small on two, 0.12-0.16 (+0.05 error) on two; the model BIC
picks is within 0.05 of the truth on every survey (within 0.02 except seed 1). On full menus the same customers gave
+0.15 to +0.17.

**Twin truth, sold-out menus (about $0.90; `out_c_tw.json`).** T62's twin truth on the mains (Gumbel noise, a t(3)
shock shared within beef and within chicken, plus the beef taste factor), true diversion to the group 0.47-0.52; same
sold-out design, per person, 2-factor tastes, seeds 1-4:

| seed | group share | errors, with share | errors, no share | LL gain | BIC |
|---|---|---|---|---|---|
| 1 | 0.46 [0.37, 0.56] | +0.04 to +0.06 | -0.14 to -0.16 | 34.3 | keeps |
| 2 | 0.32 [0.22, 0.44] | -0.004 to +0.007 | -0.13 to -0.14 | 12.8 | keeps |
| 3 | 0.31 [0.21, 0.43] | -0.006 to +0.009 | -0.12 to -0.14 | 15.8 | keeps |
| 4 | 0.23 [0.00, 0.38] (occasion 0.11) | -0.01 to -0.03 | -0.13 to -0.14 | 9.8 | keeps |

With real near-twins the share is found on every survey and the diversion is within 0.06 (within 0.03 on three);
without it the fit misses by 12-16 points, the share-proportional error HB showed in T60. With the null above, BIC on
sold-out menus made the right call in 10 of 11 surveys (kept 4 of 4 twin, dropped 6 of 7 null). On this truth and
design: sold-out menus plus a fit-with / fit-without comparison is what makes the near-twin share usable.

**T62c head-to-head, step 1: HB on the same sold-out surveys (registered 2026-11-20, approved by the user;
`t62c_small.py::test_hb`, `out_c_hb.json`).** The sold-out tests above compared the probit to the truth only. Step 1
fits Sawtooth-style HB MNL on the mains (sold-out items excluded, 20,000 iterations, 100 kept draws) on the same 8
surveys (null seeds 1-4, twin seeds 1-4, Gumbel customers) and compares cut diversion to its own group against the
per-person probit picked by BIC (with shares if the gain beats 6.9 nats, else without). Metric: absolute error, probit
- HB, mean over 4 cuts x 4 seeds per truth with a 95% t-interval; HB's 95% ranges, coverage of the truth. The probit
has no diversion ranges in these fits (step 2). Criteria as T62c: null, probit - HB not above 0 (CI containing 0 is
"no cost"); twin, probit - HB < 0 with the CI excluding 0. Maximum: 8 Modal CPU containers (4 cores) x 600 s
timeout, no retries, about $0.34. Mains only, no check / attach (M2) and no price readout (M3): those need the full
chain (step 2, priced after step 1). Claims about these truths and this design only.

**Step 1 result (2026-11-21, about $0.07): twin, a large win; null, a small cost from one survey.**

| truth | BIC pick | mean abs error, probit | HB | probit - HB (16 cuts) | per seed (n = 4) | HB ranges hold truth |
|---|---|---|---|---|---|---|
| null | with 1, without 3 | 1.8 pts | 0.7 | +1.1 [+0.1, +2.1] | +1.1 [-2.2, +4.4] | 16 of 16 |
| twin | with 4 of 4 | 2.1 pts | 13.5 | -11.4 [-12.4, -10.4] | -11.5 [-14.7, -8.3] | 0 of 16 |

Null: the cost is seed 1 alone, where BIC kept a 0.16 share by 0.4 nats (+4.6 to +5.9 pts); on seeds 2-4 the
probit picked no shares and was within 1.4 pts, as HB (within 1.6). Full menus (T62, per menu) were +5.5 [+2.9, +8.1].
Twin: HB missed by 12-15 pts on every cut (IIA), the probit by 0-6. The 16-cut interval treats cuts within a survey
as independent; they are not, and the per-seed interval is the honest one. Mains only; the probit has no diversion
ranges here.

**Step 2 timing run (2026-11-21, about $1.16; `t62.py::single_so`, `out_so_single.json`).** Full chain (T62's 21 items,
same customers, prices and errors as T62's null seed 1), 2-3 mains sold out per menu, per person, 2-factor tastes,
with shares, ranges. 950 s wall: float32 fit 491 s, float64 Newton finish to 727 s (+1.26 nats; gradient test not
passed, one parameter at a bound), ranges after. Group share 0.16 (occasion 0.00), as the mains-only fit of the same
seed. Cut diversion +4.6 to +6.5 pts (T62's per-menu probit on full menus: +6.8 to +9.2; HB -0.6 to -1.9); check
change within 1.2 cents; ranges hold the truth on 5 of 12 readouts (all 4 checks, 1 of 8 diversions; misses by 0.4 to
1.3 pts). The no-share fit (for the BIC pick) is not run yet.

**Step 2 result (2026-11-21, about $22.50 estimated from fit times; `t62.py::main_so`, `out_so.json`,
`summary_so.json`): sold-out menus keep the near-twin edge at about 9 points and cut the null cost from +5.5 to
+1.7.** Full chain, same customers as T62, 2-3 mains sold out per menu; per-person probit (2-factor tastes) with
and without the shares, picked per survey by BIC (gain > 6.9 nats); HB refitted on the same surveys with sold-out
items excluded. Absolute error, probit (BIC pick) - HB, 4 cuts x 3 seeds, 95% t-interval (per-seed interval, n = 3, in
brackets after):

| readout | null | twin | twin + hungry |
|---|---|---|---|
| BIC kept the shares | 1 of 3 (gains 11.9, 3.8, 3.1) | 3 of 3 (19-44) | 3 of 3 (457-507) |
| cut diversion, pts | +1.7 [+0.1, +3.4] / [-5.6, +9.0] | -9.3 [-10.9, -7.8] / [-12.9, -5.8] | -9.2 [-10.6, -7.8] / [-12.3, -6.2] |
| +20% price diversion, pts | +1.2 [-0.4, +2.8] | -9.2 [-10.8, -7.7] | -9.1 [-10.6, -7.6] |
| check after a cut, cents | -0.3 [-1.0, +0.4] | -0.5 [-1.2, +0.2] | -2.4 [-2.9, -1.8] |
| fries attach, pts | -0.12 [-0.20, -0.05] | -0.08 [-0.13, -0.04] | -0.14 [-0.20, -0.08] |
| mean abs error, cut diversion: probit / HB | 2.7 / 0.9 | 4.1 / 13.5 | 4.6 / 13.8 |
| ranges hold truth, cut diversion: probit / HB | 6 / 12 vs 11 / 12 | 9 / 12 vs 0 / 12 | 3 / 12 vs 0 / 12 |
| ranges, price diversion | 9 / 12 vs 11 / 12 | 12 / 12 vs 0 / 12 | 9 / 12 vs 0 / 12 |

Against T62 (full menus, per-menu probit): null +5.5 -> +1.7; twin -11.9 -> -9.3; twin + hungry -12.0 -> -9.2.
- **Null:** the cost is seed 1 again, where BIC kept a 0.16 share (gain 11.9 here; 7.3 mains only) and diversion
  was +5.2 to +6.4 pts; on seeds 2-3 BIC dropped the shares and the probit was within 1.5 pts, as HB. 2 of 3 right
  calls (with the mains-only runs: 8 of 10 null surveys dropped).
- **Near-twin truths:** HB missed by 11-16 pts on every cut (IIA), with ranges holding the truth 0 of 24 times. The
  probit overstated diversion on every cut, by +2.9 to +6.8 pts (mains only: about 0 to +6), so its edge is smaller
  than T62's (whose probit was closer on these truths). Its ranges are narrow for that bias: 12 of 24 on cut
  diversion (T62: 47 of 48).
- **Dollars:** small, as in T62; ours closer on check on twin + hungry (-2.4 cents of a 5.7-cent effect) and on fries
  attach throughout; HB's attach ranges miss more often.
- **Fit:** the "converged" flag is False on 8 of 9 with-share fits and 4 of 9 without; 3 with-share fits have a
  parameter at a bound. The convergence check below found the flag comes from the float32 stage and that fitting
  tighter moves diversion by about 1 pt: the +3 to +7 bias is not a fit stopped short.
- Claims about these truths, this menu and this design (sold-out mains) only.

**Convergence check (registered 2026-11-21, approved by the user; `t62.py::refine`, `out_so_refine.json`).** Is the
probit's +3 to +7 pt overstatement of near-twin diversion a fit that stopped short? The "converged" flag above is
the float32 L-BFGS flag AND the Newton finish's; the logged finishes stopped in 2-9 full steps, so the False may be
the float32 stage's. Twin seeds 1 and 3 (with shares): from the step 2 estimate, float64 L-BFGS (gtol 1e-7, up to 300
iterations, 2 order rounds), then a Newton finish to a predicted gain under 0.001 nats; gradient, LL, shares and cut
diversion before and after. Reading: diversion moving by under 1 pt toward the truth means convergence is not the
cause. Maximum 2 H100 x 1,000 s, no retries, about $2.44.

**Convergence check result (2026-11-21, about $1.70): not the cause.** On both surveys the float64 L-BFGS ran to its
600-iteration cap without the 1e-7 gradient test, and the Newton finish then stopped on its own test (predicted gain
0.0005 nats, 4-6 steps). The likelihood is simulated with a Genz order reset each round, so its value moves by 2-3
nats between orders and the largest gradient entry stays at 10-17 nats per unit; the reported LL went down by about 2
nats for that reason. Cut diversion error, before -> after: seed 1 +3.3 to +4.1 -> +4.4 to +5.3; seed 3 +2.9 to +6.8 ->
+1.8 to +5.6; group share 0.40 -> 0.43 and 0.45 -> 0.42. A tighter fit moves diversion by about 1 pt, in either
direction, and the overstatement stays (+2 to +5 pts). The "not converged" flags in step 2 come from the float32 stage;
the float64 finish stops on its test. Remaining candidates for the overstatement: the Gumbel noise the probit does not
have (mains only it was smaller, about +2 on average) and simulation error at M = 1,024.

**Noise-shape control and simulation rescore (registered 2026-11-21, approved by the user; `t62.py::checks`,
`out_so_control.json`, `out_so_rescore.json`).** Two candidates for the +2 to +7 pt overstatement on near-twin truths.
(1) Noise shape: twin seed 1 with normal base errors of the Gumbel's variance (same customers' tastes, prices, sold-out
pattern and t(3) group shocks), per-person probit with shares, step 2's recipe, points only. Overstatement gone (within
about 1 pt, the fit's noise floor) -> the Gumbel shape is the cause. (2) Simulation: twin seed 1's step 2 estimate and
the same with the group share moved to 0.30 and 0.20, scored at M = 1,024 and 16,384 (two seeds each). The fitted
share's lead shrinking at 16k -> simulation bias pushes the share up. Maximum 1,200 s + 600 s of H100, no retries,
about $2.20.

**Result (2026-11-21, about $1.30): the noise shape is the cause; simulation error is small.**
(1) Normal base errors, twin seed 1: group share 0.35, cut diversion error -0.8 to +1.2 pts (price -1.1 to +1.2), true
diversion 0.50-0.53; with Gumbel errors on the same survey the error was +3.3 to +4.1 (+4.4 to +5.3 refitted). The
overstatement goes away when the truth's base errors are normal: it comes from the Gumbel (logit) shape the probit
does not have. The same shape is the likeliest cause of the false share on null seed 1.
(2) Fitted share's lead in LL over the same estimate with group 0.30: 10.4 / 10.9 nats at M = 1,024, 8.9 / 9.0 at
16,384; over group 0.20: 35.9 / 37.1 and 33.4 / 33.6. Simulation at 1,024 draws favours the fitted share by 1.5-3.5
nats of 9-34 and levels shift by about 27 nats overall (biased low, as test R); seeds agree within 1.3 nats at 1k and
0.6 at 16k. Not what drives the share.
Reading: on logit-shaped customers the per-person probit puts some of the Gumbel's extra tail into the near-twin
share, overstating near-twin diversion by about 2-7 pts (and, on one null survey of 7, inventing a share). The edge
over HB holds on these truths (HB misses by 11-16 pts) but the probit's ranges do not cover that bias. Real customers'
noise shape is not known; a Gumbel-shaped noise option in the per-person fit (built for one menu, too noisy per
person as built) is the fix to test if it matters.

## Not in this test

- Repeat visits (person vs occasion across visits): the current MBC's own feature; against HB it is a separate
  test.
- Meal deals and quantities.
