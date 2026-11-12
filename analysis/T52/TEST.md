# T52 · Does the forecast's go / no-go call differ from HB logit's, and which is right? (draft 2026-11-12)

Status: **draft. Kill criteria to be set by the user; nothing runs until they are.**

## Why

Conjoint `docs/OPTIMIZER.md` "Forecast" (built 2026-11-12): the simulator turns shares into units, revenue and
profit with 95% ranges, the change against a base shelf, and the chance of clearing a hurdle, with HB logit beside
it. The level edge is already shown (E4: our forecast within ~3%, HB logit over its draws 7-20% low; T31, T34).
Untested: whether that edge changes a launch decision. This test answers: when a brand asks "does this launch add
at least $X profit a year?", how often is each model's call right?

## World (no new fits)

- Showcase fit (20 products, N = 1,000, H100) and T44 Step 1's refits at N = 100 and N = 200 (5 each, CPU), all with
  HB logit draws; truth = the showcase truth (`truth.json`, true shoppers by 20,000 common draws).
- Launches: each of the 20 showcase products in turn is the launch; base = the other 19; ours = the launch's brand
  (portfolio view), so added profit nets out cannibalization of our own products. Unit cost: one per-unit cost for
  all (0.8), price as on the showcase shelf. Market: 1,000,000 shoppers x 12 purchases a year.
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

Reported separately at N = 1,000 (1 fit) and N = 100 / 200 (10 fits).

## Kill criteria (user to set)

Proposed, for the user to accept or change:
- Claim "right go / no-go more often than HB logit" only if (1) Chosŏn minus HB logit >= ___ points with the CI
  excluding 0, at N = 1,000 and pooled N = 100 / 200 reported apart.
- If (1) fails, the level claim (E4) stands alone and the screen makes no decision claim.

## Known risks

- The truth is from our model family (as T44's caveat): favours Chosŏn. A non-probit truth (T37's fitted error
  component / cross-nested logits) would remove that; adding it is a scope change for the user to decide.
- T44 found Chosŏn's set = HB logit's set at N = 1,000; here the level and cannibalization matter, not the ranking,
  so the result may differ, but it may also tie.

## Cost

Local, CPU, no new fits: 11 fits x 20 launches x 2 forecast calls (base and scenario share all three models) at
~0.4 s (GHK at J = 20) to a few seconds each: minutes. $0.
