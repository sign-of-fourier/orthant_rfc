# T60: probit best-worst MaxDiff vs HB best-worst logit on near-duplicate items

Registered 2026-11-16, before any full-size fit (user: "Test probit on maxdiff; small test for now is fine").
Wiring checked at tiny size (60 respondents) only.

## The four checks (memory: test the edge metric)

1. **Edge claimed.** When a MaxDiff list holds near-duplicates (two claims that say almost the same thing, two
   flavours of one line), a correlated-error model sends a removed item's share mostly to its twin; HB best-worst
   logit's share of preference spreads it in proportion to the other items' shares (per person).
2. **Metric.** Diversion to the twin: of a removed twin item's share of preference over all 16 items, the fraction
   that moves to its twin; absolute error against the truth, in points. Secondary: mean absolute share error over
   all items (expected to tie; reported, not the claim).
3. **Data contains it.** Simulated: 16 items, 3 twin pairs placed among the popular items, sets of 4, 12 sets per
   respondent, the product's balanced design generator (100 versions), N = 500. Twins appear together at the
   balanced rate (about 0.6 times per respondent), not boosted.
4. **Why the outcome is not known.** The CBC result (T41 etc.) has attributes and repeated shared levels; MaxDiff
   items have none, each set shows 4 items, and the twin group is declared. Whether best-worst sets in a balanced
   design identify the twin error share at N = 500 is open. The truth is not the probit's form: Gumbel errors plus
   a t (3 df) shock shared by each twin pair; on `twin_taste` the twins' tastes are also correlated (0.6), which
   HB's full taste covariance can capture and our diagonal tastes cannot.

## Truths (3 seeds each)

| truth | twin shock (variance, = the Gumbel's) | twin taste correlation |
|---|---|---|
| null | 0 | 0 |
| twin | pi^2/6 (error correlation 0.5 within a pair) | 0 |
| twin_taste | pi^2/6 | 0.6 |

Mean utilities N(-0.3, 1), twins set at 1.0, 0.6, 0.2 (+ N(0, 0.2) for the second); taste sd 1. Best and worst
from one utility draw per set (worst = lowest of the rest). Truth readout: 200,000 simulated people, first choice
among all items and among all minus one.

## Arms

1. **Probit:** the CBC probit (`conjoint.cbc.mnp`), diagonal tastes, error share on the twin group, per-task
   likelihood (the product's CPU path), 512 draws. Best tasks as coded; worst tasks as -X over the set minus the
   best (the standard sequential coding, as the product's logit). Readout: 200,000 simulated people from the fit.
2. **Probit without shares:** the same, independent errors (isolates the share).
3. **HB logit:** the product's MaxDiff HB (`fit_hb` on `MdData.design()`), 20,000 iterations, 100 kept draws;
   readout = the product's share of preference (each person's logit share among the offered items, averaged).

## Criteria

Per truth, over the 6 twin items x 3 seeds (18 values; pairs within one survey share a fit, so the CI is
approximate), 95% t-interval:

- **Edge shows up on a truth** if probit - HB in twin-diversion absolute error is < 0 with the CI excluding 0.
- **The share does the work** if probit - probit without shares is < 0 with the CI excluding 0.
- **Null truth:** the probit should not be worse than HB (report the difference; no claim if it is a tie).
- A small test: 3 seeds per truth. A result is a result on these truths, not on MaxDiff in general.

## Cost

Modal CPU, 9 containers (one per truth x seed), 4 cores, 8 GB, timeout 1,800 s each. Maximum about $1.20
(4 x 1,800 core-s x $0.0000131 + 8 GiB x 1,800 s x $0.00000222 = $0.13 per container); expected well under.

## Results (2026-11-16; `out.json`, `summary.json`)

9 surveys on Modal CPU, about 4 min each, about $0.20 in all (maximum was $1.20). Twin-diversion error: absolute
error in points of the share of a removed twin's choosers that go to its twin, mean over 6 twin items x 3 seeds,
95% t-interval (approximate: the 6 items in a survey share a fit).

| truth | true diversion to twin | probit / no shares / HB estimate | error: probit | no shares | HB | probit - HB | probit - no shares |
|---|---|---|---|---|---|---|---|
| null | 8.9% | 10.8 / 9.0 / 8.8 | 1.8 [1.2, 2.5] | 0.4 [0.3, 0.5] | 0.6 [0.4, 0.8] | **+1.3 [+0.5, +2.0]** | +1.4 [+0.8, +2.1] |
| twin | 18.6% | 14.7 / 10.0 / 8.9 | 3.9 [3.2, 4.5] | 8.6 [8.3, 8.9] | 9.8 [9.3, 10.2] | **-5.9 [-6.7, -5.1]** | **-4.8 [-5.4, -4.2]** |
| twin_taste | 23.5% | 19.9 / 10.0 / 11.9 | 3.9 [2.4, 5.4] | 13.5 [13.0, 14.0] | 11.6 [11.0, 12.1] | **-7.7 [-9.3, -6.0]** | **-9.6 [-11.3, -8.0]** |

Estimated twin error share (fraction of error variance shared within a pair): null 0.17, 0.05, 0.05; twin 0.40,
0.49, 0.27 (truth 0.5 of the total error, heavy-tailed); twin_taste 0.78, 1.00 (at the bound), 0.39 (the share
absorbs the twins' taste correlation, which a one-choice readout cannot tell apart from an error share).

Secondary, mean absolute share error over all 16 items (points): HB 0.31 / 0.71 / 0.58; probit 0.97 / 1.15 / 1.19
(null / twin / twin_taste). HB is closer on overall shares on all three truths, including with the share off
(probit without shares 0.96 / 1.19 / 1.29).

- **Edge shows up on `twin` and `twin_taste`:** probit - HB < 0 with the CI excluding 0 on both; the error share
  does the work (probit - no shares < 0, CI excluding 0). HB, like the probit without shares, puts the twin's
  diversion near its share-proportional level (9-12%) when the truth is 19-24%.
- **Null truth: the probit is worse, by 1.3 [0.5, 2.0] points.** It estimates a twin share where there is none
  (0.05-0.17) and overstates diversion to the twin (10.8% vs 8.9%). Small, but a cost.
- **Overall shares: HB closer on every truth** (by 0.4-0.7 points). Not the claim, but a real difference. The
  truth's idiosyncratic errors are Gumbel, the logit's own form; the probit's best-worst coding and per-task
  likelihood are possible further causes (not tested).
- Claims about these three truths, 3 seeds each, N = 500, 16 items, sets of 4. Not about MaxDiff in general.
