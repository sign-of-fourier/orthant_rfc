# Features

Last updated 2026-10-27 (through T37; menu switch point, search tied to switching). What the product does, in the buyer's terms. A feature is a thing in itself;
the evidence behind it is the test list on each one, and a test can back more than one feature.
[ADVANTAGES.md](ADVANTAGES.md) (stale since 2026-10-27, not maintained) holds the technical comparisons; [USE_CASES.md](USE_CASES.md) holds the decisions
and the two tests a case must pass against the incumbent.

Scope: stated-preference conjoint (CBC, shelf CBC, menu-based choice). "Sawtooth" means Sawtooth and Conjointly as
they ship today, run their recommended way (HB, randomized first choice, simulation over posterior draws where
documented). Every result below is simulation against a known truth unless tagged otherwise; no real stated-shelf
study with a holdout has been run yet.

**Status.** **Shown**: ahead of Sawtooth's best practice in our tests. **Partial**: ahead in some tests, tied or
untested in others. **Same as Sawtooth**: works, but Sawtooth's best practice gets the same answer. **Untested**: we
expect it, nothing measures it yet.

## At a glance

| feature | what you get | status |
|---|---|---|
| [Learns how shoppers switch](#learns-how-shoppers-switch) | switching measured from the survey, no decision tree drawn up front | **shown** |
| [Better at near-duplicates](#better-at-near-duplicates) | variants of the same product split share instead of stacking it | **shown** |
| [Forecasts you can take to a hurdle](#forecasts-you-can-take-to-a-hurdle) | the volume or profit level is right, and launch go / no-go calls with it | **shown** (T52) |
| [Group readouts you can trust](#group-readouts-you-can-trust) | shares and differences for groups (age, heavy users) with ranges that hold the truth | **shown** on ranges, tie on error (T56) |
| [Volume that moves with price](#volume-that-moves-with-price) | volumetric CBC with budgets: how much a price change or launch grows the category, not only who takes share | **shown** (T54) |
| [Segments that predict](#segments-that-predict) | groups at the level of detail you choose, fitted on our model: held-out choices closer than latent class logit in T53; where groups were not clearly separated, no harm (ties HB logit) while latent class logit fell behind | **shown** (T53) |
| [Full-shelf studies](#full-shelf-studies) | 20–60 SKUs at once, estimates in minutes | **shown** at 20, partial at 60, untested at 100+ |
| [Fewer respondents for small studies](#fewer-respondents-for-small-studies) | right answer at 50 respondents where the alternative plateaus | **partial** |
| [One menu model at every size](#one-menu-model-at-every-size) | 6–30 linked menu items in one model, no switch point to get wrong | **partial**: shown against coded subsets, tie against serial cross-effects at 20–30, untested between |
| [Range and placement search](#range-and-placement-search) | the best line and store-cluster placement, chosen on how shoppers switch | **partial** (borderline) |

## Learns how shoppers switch

**What you get.** When a shopper's product is missing, the model knows where they go: to the same flavor, the same
pack, the same brand, or anywhere. It learns this from respondents' choices. You don't draw a consumer decision tree,
declare nests, or pick which attributes count for similarity before the study.

**Sawtooth today.** HB estimates what each respondent likes. How they switch comes from a rule: randomized first
choice treats products as similar if they share attribute levels, with the strength tuned to holdout shares. The rule
can't learn that shoppers stay within flavor but not within pack.

**Evidence.** Range of k of 20: 1.85 pts lower regret [1.30, 2.40] against the documented readout (T15); still
1.74 pts [1.09, 2.38] against simulation over posterior draws, with the k = 6 pick wrong on every dataset (T34).
Two logit models fitted to the choices also learn it and come within 0.27–0.35 pts (T37); neither ships in
Sawtooth or Conjointly.

## Better at near-duplicates

**What you get.** Line extensions, flavor variants and pack sizes that shoppers see as near-substitutes split share
between them, so adding a variant doesn't inflate the line's total.

**Sawtooth today.** Exact clones are handled by randomized first choice. Products that are close but not identical,
and close on some attributes but not others, get the rule's similarity, not the shoppers'.

**Evidence.** Same tests as above, on a truth where 80% of the error variance is shared by brand, flavor and pack
(T15, T34). At 60 SKUs the documented readout misplaces 1.6–2.2× more share than we do; simulation over posterior
draws closes that on shares (T31). Not claimed for exact clones.

## Forecasts you can take to a hurdle

**What you get.** Go / no-go and ROI decisions depend on the forecast's level, not only which option ranks first.
Our profit and volume forecasts land within about 3% of the truth.

**Sawtooth today.** Simulation over posterior draws forecasts 11–20% low on the range test (T34) and 7–9% low under
correlated switching at 60 SKUs (T31). The usual remedy is calibrating to sales, which a new launch doesn't have.

**Evidence.** T31, T34; the fitted logits that tie us on picks miss the level (−8 to +18%, T37). T52 (launch
forecasts against hurdles 15-30% from the truth): go / no-go right 100% vs HB logit's 79% at N = 1,000 and 93% vs
54% at 60 products; HB logit overstates a launch's added profit by 21-47% because it understates cannibalization of
the brand's own products; HB's 95% ranges held 0-57% of the time, ours 93-100%. Distinct launches at N = 100-200 tie on right calls.

## Group readouts you can trust

**What you get.** Respondent covariates (age, usage, region) go into the model itself, so each group's shares, and
the difference between two groups, come with ranges that account for the group being a sample. A joint test says
whether each covariate moves tastes at all.

**Sawtooth today.** HB can take covariates in the upper level; the usual group readout filters respondent utilities
to the group and averages them, with ranges from the posterior draws.

**Evidence.** T56 (two runs of 20 surveys, N = 300, a known truth with age and heavy-user effects and a no-effect
region): against HB logit utilities filtered to the group, group-share ranges hold the truth 97% vs 89% (+8 pts
[5, 12]) and heavy-minus-light ranges 89% vs 60% (+29 [17, 41]); the filtered ranges are too narrow. Share error ties.
Joint test: power 100% / 90%, no-effect covariate flagged 0 of 20 (F version; the plain chi-square flagged 3 of 20).
HB with covariates in its upper level (Sawtooth's option) is not tested; the comparison is the filtered readout.

## Volume that moves with price

**What you get.** Volumetric CBC fitted with each respondent's budget: unspent money is the option to buy nothing
more, extra units lose appeal, and switching between similar products is learned. Scenarios show units, revenue,
the category total and how a price change or a launch moves it, with ranges.

**Sawtooth today.** Their documented approach: HB logit on the allocations with a None row (max volume minus units
bought), volume = share x max volume.

**Evidence.** T54 (20 surveys, a budget truth with satiation and switching), units per respondent, truth / ours /
Sawtooth's approach: price cut +0.257 / +0.259 / +0.142; every price +20% -0.498 / -0.506 / -0.341; launch incremental
+0.111 / +0.108 / +0.180. Units per product closer than both Sawtooth's approach and MDCEV. Ranges cover 85-100%.

## Segments that predict

**What you get.** The market summarised as the number of groups you choose (a resolution, not a count of real
segments: tastes blend between groups), fitted on our model: each class has its own tastes, and the spread within a class
and how shoppers switch carry over. Each class's size comes with a range, each respondent gets their chance of
being in each class, and the simulator shows shares per class.

**Sawtooth today.** The Latent Class module fits a mixture of logits: classes with their own tastes, no spread
within a class, independent errors.

**Evidence.** T53 (2 x 20 surveys, N = 300, a known truth of three classes sized 50 / 30 / 20%), against latent class
logit: held-out choices ahead in both truths (+3.2 log-likelihood per 300 respondents [1.5, 4.8] and [1.7, 4.7]);
with shared switching, class shares 1.9 vs 2.5 pts from truth (-0.5 [-0.9, -0.2]) and market shares 0.9 vs 1.4
(-0.4 [-0.6, -0.3]); class sizes covered 95%. Where each class switches its own way, shares tie. Fitting switching
by class bought nothing. In condition A, BIC chose 2 classes where the truth was built with 3 (16 of 20); the
screen shows BIC without choosing for you. With more spread inside each class (condition C, 0.8 instead of 0.3) the held-out edge
grows about tenfold (+32.7 [29.2, 36.2]; hit rate 51.0% vs 45.9%) and market shares stay ahead (1.1 vs 1.6 pts);
there the classes overlap, nobody separates respondents well, and our class-size ranges cover only 75%.

## Full-shelf studies

**What you get.** Test the shelf as shoppers see it, 20–60 SKUs at once, with switching learned across all of them.
Estimates come back in minutes at cents per run: 0.35–2.2 min at 20 SKUs, 3.7 min at 60.

**Sawtooth today.** HB itself handles large shelves in minutes. Learning switching at that size did not exist as a
practical option: the same estimate took about 4.5 h at 20 SKUs before (T18). That is why the industry uses a rule.

**Evidence.** T18 (20 SKUs), T31 (60 SKUs). At 60 SKUs the picks tie simulation over posterior draws; the gain there
is the forecast level. Beyond 60 SKUs untested.

## Fewer respondents for small studies

**What you get.** For small choice sets (up to 6 options, e.g. price or cost trade-offs), the right answer from
about 50 respondents.

**Sawtooth today.** HB with randomized first choice has a regret floor of about 5 pts that more respondents don't
lower; over posterior draws it halves to about 3.5 pts and stays flat.

**Evidence.** T20; T35 (ahead on one of two truths, +4.5 pts, p 0.008; not significant on the other). On real
stated data with no error correlation (Swissmetro, T22) the gain is negligible. Not tested against a structural
logit fitted to the choices.

## One menu model at every size

**What you get.** Menu-based choice with any number of linked items (options, add-ons, bundles) in one model, with
every pair's dependence estimated. The method doesn't change as the menu grows.

**Sawtooth today.** The model changes with menu size. Coding every combination grows as 2^k, so it is practical only
for a few items; Sawtooth's guidance stops it around 8 items (256 combinations) and gives no exact switch point. Mid-size
menus are split into sections coded that way and treated as independent of each other (coded subsets); large menus
move to serial cross-effects.

**Evidence.** Against coded subsets: 28 vs 146 flips of 240 at 6–12 items (T2), 50 vs 207 at 20–30 (T14). Against
serial cross-effects at 20–30 items: tie, 49 vs 50 (T33). Serial cross-effects at 6–12 items, the size where an
analyst has to choose, is untested.

## Range and placement search

**What you get.** For a brand: which products to put in a line (up to 6) and which store clusters to place each in,
picked on a model that knows how shoppers switch. There are too many combinations to try every one, so an optimizer
searches them.

**Sawtooth today.** The same kind of search on logit share of preference or randomized first choice.

**Evidence.** At a fixed 300 s, 0.35 / 0.75% regret against 0.91 / 2.32% (logit) and 2.49 / 3.60% (randomized first
choice) on an estimated / stress truth (T25). Every gap is under 3 $ per 1,000 trips, two seeds, and the estimated
truth (from purchase data [RP]) had no switching structure, so the switching feature was barely exercised. The search
speed is not the edge: a simulator built the same way as randomized first choice searches as fast or faster (T26).
Any advantage here is [learns how shoppers switch](#learns-how-shoppers-switch) applied to line and placement; a test
on a truth with switching structure would settle it.
