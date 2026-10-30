# Analysis plan: does tuning each network change the conclusions? (written 30 October 2026, before the run)

Addendum to `ANALYSIS_PLAN_2026-10-28.md`, with the same reporting rules: every planned contrast is reported
whichever way it goes, nothing below is changed after seeing results, and anything new needs a further dated
addendum before it is run.

## Why

Every network in the paper shares one training recipe (learning rate 1e-3, 15 epochs, no per-model tuning),
and the paper lists this as a threat to internal validity. A reviewer can argue that a network looks weak only
because the recipe does not suit it. This study tunes each primary network without touching the test data and
asks whether that changes any conclusion.

## Design (`run_tuning_study.py`)

- **Networks:** the five of the primary family: CNN, CNN+HP, PAC-HP, PAC-1DCNN, WDCNN-s.
- **Protocols:** P2 (CWRU fault-size hold-out, 3 folds x 5 seeds) and P4 (Paderborn real-damage
  cross-validation at N15_M07_F10, 10 folds x 2 seeds). Mixed training regime only, to halve the cost.
- **Search space:** learning rate {3e-4, 1e-3, 3e-3} x epochs {15, 30}: six recipes, the default among them.
  Everything else (AdamW, weight decay, batch size, training noise) stays as in the paper.
- **Selection, inside each outer fold and seed, on training data only:**
  - P2: the first training defect size in FAULT_SIZES order is the inner validation fault set; Normal windows
    are split by time (inner training before 0.60 of each recording, inner validation from 0.61 to 0.79).
  - P4: the last of the three training bearings of each class is the inner validation bearing.
  - Score: mean macro-F1 on the inner validation windows, clean and impaired like the training data (mixed
    spectrum, fixed seed). One 30-epoch run per learning rate, scored after epochs 15 and 30.
- **Final models:** the chosen recipe and the default recipe are each retrained on the whole training set in
  the same run, so the tuned and default models come from the same machine, and tested on the 14 usual test
  conditions with the same test noise as the main studies.

## Tests

Paired Wilcoxon signed-rank tests on macro-F1 over the (fold, seed) pairs, Holm-corrected within each family
and protocol:
- **tuning** (5 contrasts x 14 conditions = 70 tests): each network tuned minus default;
- **tuned-primary** (4 contrasts x 14 = 56 tests): CNN+HP - CNN, PAC - PAC-HP, PAC - CNN and PAC - WDCNN-s,
  all tuned. These repeat the paper's primary questions with tuned networks. (PAC - Env-RF is left out because
  the forests are not tuned here.)

Also reported, descriptively: the recipes chosen per network, and the tuned networks' clean macro-F1 range
against random guessing.

## What would change the paper's conclusions

- A tuned network clearly above chance where the default ones are not (for P4, more than the default networks'
  largest margin above chance).
- A tuned-primary contrast significant in the opposite direction to the paper's result, or PAC-1DCNN becoming
  significantly better than the standard CNN with unseen defect sizes or bearings.

Either would be reported in the main text. If tuning changes nothing, the paper's sentence that a model needing
a different recipe may be disadvantaged is replaced by this result.

## Expectation stated in advance

Small gains from tuning, no change in any conclusion, because the 30-epoch check in the paper already showed the
shared recipe is not what holds the networks back.

## Outcome (added 30 October 2026, after the run)

Run as planned on the lab workstation on 30 October 2026 (P2 10:05-12:26, P4 10:05-12:56; `results/tuning/`,
PR #17); nothing in the design was changed. Reported in the paper, Section VI-H. Tuning changed no network
significantly in P2 or P4, and the tuned networks stay close to chance in P4. One criterion of this plan was
met: with tuned recipes PAC-1DCNN is significantly better than the standard CNN with unseen defect sizes in one
of 14 P2 conditions (low-pass noise at 0 dB, +4.6 points, 15/15 runs), as is CNN+HP (+7.9, 13/15). Both margins
are similar with the default recipe in the same run (+4.6, 13/15 and +9.2, 14/15). As planned, the paper reports
this in the main text and qualifies its statements that PAC-1DCNN is never significantly better than the
standard CNN with unseen defect sizes.
