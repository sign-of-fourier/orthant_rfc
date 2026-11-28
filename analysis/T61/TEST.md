# T61: soft-drink out-of-stock pilot (first fielded survey; Prolific + Sawtooth Discover)

Drafted 2026-11-16 for review; **not registered until the user approves the instrument**. Design: `design.py` ->
`tasks.csv`, `instrument.md`.

## Purpose

1. A real-data signal at pilot cost: when a drink is out of stock, where do the people who chose it go? Measured
   directly (the same shelf with and without the drink), so no model is needed to read it.
2. The pipeline: Prolific -> Discover -> export -> Chosŏn, end to end, before any larger study.
3. A prediction check the full study (later, N ~ 800) and published out-of-stock studies can confirm or refute.

## The four checks (memory: test the edge metric)

1. **Edge claimed:** substitution concentrates on near-twins (sugar-free colas among themselves; regular colas
   among themselves); the standard logit assumption spreads a lost drink's buyers in proportion to share.
2. **Metric:** observed diversion from the removed drink to its own group vs the share-proportional (IIA) benchmark.
3. **Data contains it:** three sugar-free colas (Diet Coke, Coke Zero Sugar, Pepsi Zero Sugar), three regular
   colas (Coca-Cola, Pepsi, store-brand cola), two non-colas (Sprite, Dr Pepper); four out-of-stock pairs.
4. **Why not known:** no public stated-choice data with observed out-of-stock switching (T59 lacked it); whether the
   group concentration is large enough to see at N = 50 is open. If it is not there, that is the pilot's result.

## Instrument (about 5 minutes)

- **Intro / consent:** a short study about soft drinks, about 5 minutes, answers anonymous, aggregate results may be
  published; continue = consent.
- **Context (shown above every task):** "You're at a convenience store buying one cold 20-oz bottle for yourself.
  These are the drinks in the cooler today, at these prices. Which would you buy?" Out-of-stock tasks add one line:
  "Today, <drink> is sold out."
- **12 choice tasks** (single-select; drink order randomized per respondent if Discover allows, "I wouldn't buy any
  of these" fixed last): 7 design tasks (all 8 drinks, prices varied, each drink's 4 levels used 2-2-2-1 times;
  national brands $1.99-2.89, store brand $1.29-2.19), 4 out-of-stock copies (D1 without Coca-Cola, D2 without Diet
  Coke, D3 without Coke Zero Sugar, D4 without Pepsi; each 4+ tasks after its original), 1 repeat of D5 (last).
- **Attention check** (between tasks 6 and 7): "To show you're reading, please choose 'Sprite' below" with the
  task's usual options.
- **Profile (after the tasks):** how often you drink soda (daily / a few times a week / weekly / less / never);
  regular or diet/zero-sugar usually (regular / diet or zero / both / don't drink soda); which one of the 8 you buy
  most often (+ "none of these").
- **Closing:** "Was anything confusing?" (optional text). End page shows the Prolific completion code (redirects are
  locked on the free Discover plan).

## Analysis (to register with the instrument)

Exclusions, in advance: failed attention check; total time under 90 s; "never" drinks soda (reported separately).

- **Primary (model-free):** pooled over the 4 pairs, among respondents who chose drink X in the original task:
  the share choosing a drink in X's group (sugar-free colas; regular colas) in the out-of-stock task, vs the IIA
  benchmark = the same group's share among the other choices in the original task (all respondents not choosing
  X). Difference with a 95% CI by bootstrap over respondents. Also per pair, and the share choosing "none".
- **Noise baseline:** switching rate between D5 and its exact repeat; out-of-stock switching to the group is read
  against it.
- **Secondary (reported, no claim at N = 50):** HB logit and Chosŏn's probit (error shares on cola group and on
  sugar) fitted on the 7 design tasks, predicting the 4 out-of-stock tasks (diversion vs observed).
- **External comparison:** published retail out-of-stock studies (Gruen, Corsten & Bharadwaj 2002; figures to be
  checked before citing) on substitution within brand / category.

Reading registered: a group-diversion excess over IIA with the CI above 0 is the pilot's positive signal; a CI
including 0 is reported as no signal at this size, on this category.

## Cost

Prolific, 50 places, about 6 minutes at $12/hour ($1.20) + 42.8% fee: maximum about $86, charged at publish (the
enforcement: Prolific holds the funds; places fixed). Discover free plan: $0.

## Results

**Soft launch, 5 places (finished 2026-11-21).** 6 started, 5 finished (one left after the tasks; it chose the same
drink on all 12 tasks and failed the check). Median 174 s (98-296), about half the 6-minute estimate. Exclusions as
registered: 2 of the 5 failed the attention check (each picked a cola there, in 3-4 s, and otherwise answered like a
consistent buyer); none under 90 s; none "never". Usable: 3 of 5. One "confusing" answer, "Nope!". Not pooled with the
main 50; not analysed.

**Changes for the main 50 (2026-11-21, approved by the user).** The attention-check page now shows its instruction
in a highlighted box headed "Attention check" (it looked like a choice task before); the exclusion rule is unchanged.
The intro says about 4 minutes (was 5); the Prolific estimate is set to 4 minutes on Prolific, $0.80 per place at
$12/hour: maximum about $57 for 50 places with the 42.8% fee.
