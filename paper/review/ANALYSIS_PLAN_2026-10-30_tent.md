# Analysis plan: does entropy-minimising test-time adaptation (TENT) do better than AdaBN? (written 30 October 2026, before the run)

Addendum to `ANALYSIS_PLAN_2026-10-28.md`, with the same reporting rules: every planned contrast is reported
whichever way it goes, nothing below is changed after seeing results, and anything new needs a further dated
addendum before it is run.

## Why

AdaBN is the paper's strongest positive result: re-estimating the batch-norm statistics on the unlabelled test
windows significantly helps every batch-norm network at -5 dB, but does not reliably help on clean data. AdaBN
only re-normalises; it learns nothing from the test data. A reviewer can ask whether a method that does adapt
some weights at test time would also close part of the clean gap between training and unseen bearings, which
would weaken the conclusion that generalising across bearings, not noise, is the limit. TENT (Wang et al.,
ICLR 2021, arXiv 2006.10726; MIT-licensed code at github.com/DequanWang/tent) is the standard method of this
kind: it uses test-batch statistics and updates the batch-norm scale and shift to lower the entropy of the
model's predictions.

## Design

- **Method (`common.tent_predict`), following the authors' code:** a copy of the trained network normalises
  with each test batch's own statistics (no running statistics) and updates only the batch-norm scale and
  shift, with one Adam step per batch (learning rate 1e-3, betas 0.9/0.999, no weight decay) on the mean
  softmax entropy. Each batch is predicted before its update. Adaptation restarts from the trained weights for
  every test condition, as in the authors' CIFAR-10-C evaluation, which resets for every corruption and
  severity. The windows of a condition are visited once, in a random order fixed by the seed, in
  `ceil(n / 128)` near-equal batches (at most 128; 128 is the default test batch of the authors' code), so that
  no batch is tiny. The networks have no dropout, so the rest of the network is in evaluation mode.
- **Models:** the five batch-norm networks (CNN, CNN+HP, PAC-HP, PAC-1DCNN, WDCNN-s), each without
  adaptation, with AdaBN and with TENT. The three variants of a network share its trained weights in a run,
  so each comparison differs only in the test-time step.
- **Runs:** the same as the lab AdaBN runs: P2 (CWRU, 3 folds x 5 seeds) and P3 and P4 at all four
  Paderborn operating settings, both training regimes, default recipe, written to
  `results/lab_tent/{cwru,pu_<setting>}`. These runs retrain the networks, so their no-adaptation and AdaBN
  numbers are a further repeat of the lab runs, not new findings.
- **Unchanged:** test conditions, test-noise seeds, metrics and training recipe.

## Tests

Paired Wilcoxon signed-rank tests on macro-F1 over the (fold, seed) pairs, Holm-corrected within each family,
training regime, protocol and setting, as for the other families:
- **tent** (E1-E5, 5 contrasts x 14 conditions = 70 tests): each network with TENT minus the same network with
  AdaBN;
- **tent-base** (E6-E10, 70 tests): each network with TENT minus the same network without adaptation.

## What would change the paper's conclusions

- TENT significantly better than AdaBN at -5 dB for most networks: the paper then reports that a test-time
  method that adapts weights helps beyond re-normalisation, alongside the AdaBN result.
- TENT significantly better than no adaptation on clean data with unseen bearings or defect sizes (P2, P3 or
  P4) for any network: this would weaken "bearings, not noise, limit these models" and would be reported in the
  main text, with that conclusion qualified.
- TENT significantly worse than no adaptation in any condition: reported as a failure mode of entropy
  minimisation on these test sets.

## Expectation stated in advance

TENT close to AdaBN, perhaps slightly better under strong noise, and no clean gain where AdaBN had none,
because entropy minimisation sharpens the predictions the network already makes and cannot supply what it
never learned about unseen bearings.

## Outcome (added 31 October 2026, after the run)

Run as planned on the lab workstation from 30 October 19:15 to 31 October 09:03 (`results/lab_tent/`, PR #20),
sharing the GPU with other work and paused once in between; nothing in the design was changed. Reported in the
paper, Section VI-I and Table XIII.

- TENT was not significantly better than AdaBN at -5 dB for most networks: never in P4, in 6 of 30 P2 tests and
  7 of 120 P3 tests, while it was significantly worse in 4, 9 and 77 of them. The first criterion was not met.
- TENT was significantly better than no adaptation on clean data in 9 of 40 P3 tests (at N09_M07_F10 and
  N15_M01_F10, by 4.5 to 16.4 points), and in none in P2 or P4. The second criterion was met. As planned, the paper
  reports this in the main text and qualifies the conclusion: at these settings the networks without adaptation
  score 21.6 to 31.0% against 30.4% for random guessing, and the best network with TENT reaches 38.9%.
- TENT was significantly worse than no adaptation on clean data in 9 P3 tests (N09_M07_F10 and N15_M07_F04, by
  1.3 to 8.9 points), and in further noisy P3 conditions. The third criterion was met and is reported as a failure
  mode of entropy minimisation.

The expectation was right for P2 and P4. In P3, TENT both raised and lowered clean scores, as AdaBN had done.

