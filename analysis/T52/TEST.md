# T52 · CBC forecast: what our model's launch forecast gets right that HB logit's does not (draft 2026-11-12)

Status: **run 2026-11-12. Every measure passes (CI excludes 0, in our favour) except two at N = 100 / 200 on distinct launches.**

## Why

Conjoint `docs/OPTIMIZER.md` "Forecast" (built 2026-11-12): the simulator turns shares into units, revenue and
profit with 95% ranges, the change against a base shelf, and the chance of clearing a hurdle, with HB logit beside
it. The level edge is already shown (E4: our forecast within ~3%, HB logit over its draws 7-20% low; T31, T34).
Untested: whether that edge changes a launch decision. This test answers: when a brand asks "does this launch add
at least $X profit a year?", how often is each model's call right?

Scope (user, 2026-11-12): not only accuracy. The question is what the forecast tells a brand that HB logit's does
not: where the launch's volume comes from (switching, cannibalization of our own products), whether near-duplicates
(line extensions) are handled, and whether it runs at shelf scale. Module: CBC (the forecast card in the CBC
simulator).

## World (no new fits)

- Showcase fit (20 products, N = 1,000, H100) and T44 Step 1's refits at N = 100 and N = 200 (5 each, CPU), all with
  HB logit draws; truth = the showcase truth (`truth.json`, true shoppers by 20,000 common draws).
- Launches: each of the 20 showcase products in turn is the launch; base = the other 19; ours = the launch's brand
  (portfolio view), so added profit nets out cannibalization of our own products. Unit cost: one per-unit cost for
  all (0.8), price as on the showcase shelf. Market: 1,000,000 shoppers x 12 purchases a year.
- Launch types, reported apart: near-duplicate (another product of the same brand and flavor is on the base shelf,
  e.g. a new pack) and distinct (no same brand-flavor product on the base).
- Scale arm: T41's 60-product fits (5 `uneven` surveys, N = 1,000, H100, with HB logit; saved in
  `analysis/T41/out/`), the same launches and hurdles on a 60-product shelf (simulated shoppers, not GHK).
- Hurdles per launch: true added profit x 0.7, 0.85, 1.15, 1.3 (each decision has a right answer; at x 1.0 there
  is none). 20 launches x 4 hurdles = 80 decisions per fit; 11 fits.

## Arms

- Chosŏn: the forecast card as shipped (`conjoint.cbc.forecast.forecast`), model rows.
- HB logit: the same call, hb_logit rows (its kept posterior draws, averaged over respondents).
- Decision rule (both): go if the stated chance of clearing the hurdle is at least 50%.

## Measures (95% CIs by bootstrap over launches, fits held as blocks)

1. Right calls: share of the 80 decisions per fit where go / no-go matches the truth; Chosŏn minus HB logit, points.
2. Stated chance vs outcome: Brier score of the chance (lower is better).
3. Added profit error: absolute error in $ and as % of the truth, per launch.
4. Range coverage: share of launches whose true added profit lies inside each model's 95% range.
5. Where the volume comes from (the information measures): per launch, absolute error in units lost by our existing
   products (cannibalization), taken from competitors, and new to the category, each as points of the launch's
   true units; near-duplicate and distinct launches apart. This is where switching should show.
6. Scale: forecast time per scenario at 20 and 60 products; measures 1-5 on the 60-product arm.

Reported separately at N = 1,000 (1 fit) and N = 100 / 200 (10 fits).

## Kill criteria (user, 2026-11-12: statistical significance)

- Each measure (1, 2, 3, 5; per launch type and per size) supports a claim only if Chosŏn minus HB logit is in our
  favour with its 95% CI excluding 0. No minimum size; the size is reported with the claim.
- A measure that fails gets no claim; the others stand on their own. The level claim (E4) stands regardless.

## Known risks

- The truth is from our model family (as T44's caveat): favours Chosŏn. A non-probit truth (T37's fitted error
  component / cross-nested logits) would remove that; adding it is a scope change for the user to decide.
- T44 found Chosŏn's set = HB logit's set at N = 1,000; here the level and cannibalization matter, not the ranking,
  so the result may differ, but it may also tie.

## Cost

Local, CPU, no new fits: 11 fits x 20 launches x 2 forecast calls (base and scenario share all three models) at
~0.4 s (GHK at J = 20) to a few seconds each: minutes. $0.

## Results (2026-11-12; `t52.py`, `signed.py`, `out/rows.json`, `out/summary.json`, `out/signed.json`, `t52.log`)

Ran as designed: 11 showcase fits x 20 launches x 4 hurdles, 5 T41 fits x 6 launches x 4 hurdles; 46 min on the
CPU box, $0. Card check: the shipped forecast card's hurdle chance equals the script's (0.19 = 0.19). Every T41
launch has a same brand-flavor product on the shelf (the other pack), so world B is near-duplicates only. A
simulator bug surfaced on the N = 100 refits (a parameter draw with near-zero own-product variance could not be
factored); fixed in conjoint 379b497 (jitter only for draws that fail), then the run resumed.

Mean, 95% CI by bootstrap (fits resampled, launches within). Ours vs HB logit; diff = ours - HB.

| group | n | right calls | Brier | added-profit error, % of truth | truth in 95% range | source-of-volume error, pts of launch units |
|---|---|---|---|---|---|---|
| showcase N = 1,000, all | 20 | 100% vs 79% [70, 88]: +21 [13, 30] | 0.003 vs 0.20 | 4.3 vs 21.6: -17 [-24, -11] | 100% vs 25% | 1.8 vs 8.7: -6.9 [-8.4, -5.4] |
| ... near-duplicate | 8 | 100% vs 69%: +31 [16, 44] | 0.002 vs 0.31 | 4.7 vs 31.5: -27 [-36, -18] | 100% vs 0% | 1.9 vs 11.7: -9.9 [-11.2, -8.8] |
| ... distinct | 12 | 100% vs 85%: +15 [4, 25] | 0.003 vs 0.13 | 4.0 vs 14.9: -11 [-18, -4] | 100% vs 42% | 1.8 vs 6.7: -4.9 [-6.5, -3.4] |
| showcase N = 100 / 200, all | 200 | 88% vs 77%: +11 [5, 17] | 0.09 vs 0.17 | 14.3 vs 23.2: -8.9 [-12.0, -5.6] | 93% vs 57% | 5.0 vs 8.9: -3.8 [-4.6, -3.0] |
| ... near-duplicate | 80 | 90% vs 72%: +18 [10, 25] | 0.08 vs 0.24 | 14.0 vs 29.7: -16 [-21, -10] | 95% vs 45% | 4.8 vs 10.9: -6.0 [-7.0, -5.0] |
| ... distinct | 120 | 87% vs 81%: +6 [-0.4, 13] **(fails)** | 0.09 vs 0.13 | 14.5 vs 18.9: -4.4 [-7.8, -0.9] | 91% vs 64% | 5.2 vs 7.5: -2.4 [-3.3, -1.3] |
| T41 60 products (all near-duplicate) | 30 | 93% vs 54%: +38 [32, 44] | 0.05 vs 0.45 | 5.9 vs 47.2: -41 [-48, -34] | 93% vs 0% | 2.2 vs 15.4: -13 [-15, -11] |

Source of volume split (diff, pts): cannibalization of our own products -9.3 (N = 1,000), -6.5 (N = 100 / 200),
-14.9 (60 products); taken from competitors -8.6, -3.4, -20.3; new to the category -2.9, -1.6, -4.2. One more
failure: taken from competitors on distinct launches at N = 100 / 200, -1.5 [-3.7, +0.8].

Direction (`signed.py`, mean signed error): HB logit overstates the launch's added profit (+20.6% showcase N =
1,000, +46.7% at 60 products) because it understates the cannibalization of the brand's own products (-12.0 and
-17.6 pts of the launch's units). Ours: +2.6% / -4.2% and -2.7 / +1.7 pts.

Read with care:
- Note: the truths here switch through correlated errors by brand / flavor / pack (the showcase and T41 worlds).
  A result on a dataset is a result on that dataset's distribution (user, 2026-11-12: no special caveat for this
  one); logit-truth runs below as a note.
- Hurdles at true added profit +/- 15% and 30%: with ours ~4% off at N = 1,000 every call is right by
  construction; the measure says HB logit's errors are large enough to cross hurdles that far away.
- One launch set per fit; launches within a fit share the fit's errors (the bootstrap resamples fits as blocks
  where there are several; N = 1,000 is one fit, so its CI is over launches only).
- Time: forecast shares 8.5 s per launch at 20 products on this box (both models, base and scenario, 201 rows),
  18 s at 60 products (simulated shoppers).

**Verdict (kill rule: CI excludes 0 in our favour):** passes on every measure at N = 1,000 and at 60 products, for
near-duplicate and distinct launches; at N = 100 / 200 passes on all but right calls and taken-from-competitors for
distinct launches. Claimable: on launches, our forecast's go / no-go calls, stated
chances, added profit, ranges and source of volume are closer to the truth than HB logit's, most of all for line
extensions and full shelves.

## Note: logit truths (2026-11-12; `t52b.py`, `out/rows_b.json`, `out/summary_b.json`, `t52b.log`)

User 2026-11-12: run it since it's free, keep as a note. Tutorial design, 5 surveys per truth at N = 300 (12 tasks of
4 + none), fitted as production (diagonal tastes, brand / flavor / pack shares, 256 draws, HB logit 20,000 iterations;
about 3 min per fit on the box). 8-product shelf with 3 line-extension pairs; each product in turn the launch, ours
= its brand; hurdles as above; truth by 400,000 shoppers. 70 min, $0.

- **ec**: error-component mixed logit (T37's kind; component SDs from T37's EC fit: brand 0.19, flavor 1.36, pack
  1.43, none 1.69; Gumbel kernel). A market that switches by level, but not by our model's errors.
- **s0**: mixed logit without error components: no switching beyond tastes; HB logit's own model.

| truth | right calls | Brier | added-profit error % | truth in 95% range | cannibalization error, pts | all sources, pts |
|---|---|---|---|---|---|---|
| ec (n = 40) | 93% vs 94%: -0.6 [-6.9, +6.3] | 0.046 vs 0.043 | 8.2 vs 10.6: -2.4 [-5.7, +0.9] | 90% vs 63%: **+28 [5, 50]** | 2.7 vs 4.6: **-1.9 [-3.5, -0.2]** | 3.2 vs 4.4: **-1.2 [-2.3, -0.2]** |
| s0 (n = 40) | 94% vs 98%: **-4.4 [-8.8, -0.6]** | 0.042 vs 0.017 | 8.3 vs 6.4: +1.9 [-1.2, +4.8] | 90% vs 78%: +13 [-5, 30] | 2.9 vs 2.4: +0.5 [-0.7, +1.7] | 3.3 vs 2.7: +0.6 [-0.2, +1.3] |

Bold: CI excludes 0. Read: in a market that switches by level through a logit, our ranges hold far more often
and cannibalization is closer; go / no-go calls and added profit tie. In a market with no switching (HB logit's
own model), HB logit's calls are right a little more often (98% vs 94%) and the rest ties: the cost of
estimating switching that isn't there, at N = 300.
