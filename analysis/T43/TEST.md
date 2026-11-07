# T43 · A consumer decision tree vs none (2026-11-07)

## Why

User, 2026-11-07: with Chosŏn no consumer decision tree (CDT) is needed, and a tree is usually an oversimplification.
Show (1) no tree is needed and (2) a tree is a simplification that adds error. Case-study goals apply (show the
agreed wedge; no pass/fail on settled gaps). T37 is cited, not re-tested: a cross-nested logit fitted to the choices
came within 0.27 points of MNP on T34's assortment, with allocations declared by hand.

## Setup (`t43.py`, `out/<truth>_r<rep>/result.json`, `out/summary.json`)

- T41's 60-product world and surveys (2,000 respondents, 15 tasks of 12 + none, 6 holdout tasks).
  - `uneven` (T41, 5 surveys): switching along flavor .40, brand .25, pack .05 at once (crossed; no tree holds it).
  - `tree` (new, 3 surveys, guard): a real tree, flavor -> brand -> pack: a shock per flavor (.40), one per flavor x
    brand branch shared by its two packs (.25), the product's own (.35). Chosŏn fitted as shipped (brand, flavor,
    pack; it has no flavor x brand term), H100 6.3-8.5 min each.
- Trees: the 6 orders of brand (B), flavor (F), pack (P), e.g. BFP = brand first, flavor within brand, then pack.
  BFP is "the usual tree" (what a category manager would likely draw).
- Arms: Chosŏn (no tree); HB logit share of preference (no tree); per tree a pooled three-level nested logit fitted
  to the choices by ML (`nl`, 1-3 s each; likelihood checked against the simulator formula to 1e-10) and HB
  respondent means in a nested-logit simulator with the tree's nests, nest scales and overall scale tuned on the
  holdout tasks (`hbnl`, as RFC is tuned).
- Scored as T41 Part B (corrected): diversion from each of the 60 shelf products vs the truth (TV, same brand /
  flavor / pack); each brand: cut 3 of 10 (regret, forecast), launch (cannibalization, added profit).
- "Which tree": the one with the lowest holdout error, per survey, as a practitioner would pick.

## Results

`uneven` (5 surveys): truth same flavor 45.2%, brand 35.9%, pack 55.8%; true launch cannibalization 38.8%.

| arm | same flavor | same brand | misplaced | launch cannibalization (abs err) | added profit abs err | brand cut forecast err |
|---|---|---|---|---|---|---|
| Chosŏn | 47.1% | 38.6% | **9.3%** | 41.4% (2.8) | **7%** | **2.3%** |
| HB, no tree | 18.6% | 17.2% | 37.2% | 18.9% (20.0) | 47% | 6.7% |
| usual tree BFP, nested logit | 25.8% | 35.5% | 32.3% | 38.9% (3.0) | 10% | 8.1% |
| usual tree BFP, HB + tree | 29.4% | 34.5% | 33.7% | 38.5% (7.0) | 19% | 10.4% |
| best tree FBP, nested logit | 40.1% | 22.8% | 26.7% | 26.4% (12.4) | 28% | 7.5% |
| best tree FBP, HB + tree | 42.3% | 27.7% | 25.3% | 32.1% (6.7) | 18% | 7.7% |
| other 4 trees | 13-36% | 12-35% | 27-37% | 13-36% (3-26) | 14-56% | 7-10% |

- **Every tree misplaces 2.7-4x as many buyers as Chosŏn** (25-37% vs 9%). A tree holds one attribute at the top:
  the brand-first tree gets brand switching right and flavor half wrong; the flavor-first tree the reverse.
- **The tree the holdout picks is FBP on all 5 surveys** (both arms), so tree choice is stable here, not noisy. The
  error is systematic: the picked tree under-counts brand switching (23-28% vs 36%), so it understates a launch's
  cannibalization (26-32% vs 39%) and overstates its added profit by 18-28%. The usual brand-first tree gets
  cannibalization right (38-39%) but misplaces a third of buyers and misses flavor. Which question a tree answers
  well depends on which tree was drawn; no tree answers both.
- Brand cut forecasts: trees 7-10% off, Chosŏn 2.3%.

`tree` guard (3 surveys; the truth is the FBP tree): truth same flavor 45.5%, brand 25.5%, pack 49.9%; true
cannibalization 28.8%.

| arm | misplaced | cannibalization (abs err) | added profit abs err | brand cut forecast err |
|---|---|---|---|---|
| Chosŏn (no flavor x brand term) | 14.1% | 30.0% (2.3) | 4% | 2.4% |
| right tree FBP, nested logit | 13.5% | 26.4% (4.3) | 9% | 8.7% |
| right tree FBP, HB + tree | 12.6% | 32.4% (3.6) | 6% | 8.9% |
| usual tree BFP | 23.7-25.3% | 34-39% (5.5-10.0) | 8-14% | 10-12% |
| HB, no tree | 27.9% | 19.3% (9.5) | 25% | 8.0% |

- When the world is a tree and the right tree is drawn, it ties Chosŏn on where buyers go (12.6-13.5% vs 14.1%), and
  the holdout picks it every time. Chosŏn still forecasts closer (cut 2.4% vs 8.7-8.9%; launch gain 4% vs 6-9%).
  Drawing the usual brand-first tree instead doubles the misplaced buyers (24-25%).

## For the case study

1. No tree needed: Chosŏn's fit takes no tree, nests or scales; the tree route needs a tree (6 single-hierarchy
   orders here) and nest scales, fitted or tuned.
2. A tree adds error where switching is crossed: 2.7-4x the misplaced buyers of no-tree Chosŏn, and whichever tree
   is drawn, one of the brand questions comes out wrong (the usual tree misses flavor; the best-fitting tree
   overstates launch profit 18-28%). Not "noise": the error is systematic and repeats on every survey.
3. Guard: where the category really is a tree, the right tree ties Chosŏn on switching; Chosŏn needs no one to know
   which tree it is.
