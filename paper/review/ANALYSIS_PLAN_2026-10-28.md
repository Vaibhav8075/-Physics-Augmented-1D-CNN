# Analysis plan for the lab-workstation experiments (written 28 October 2026, before any of them was run)

This file fixes the questions, models, tests and reporting rules of the next experiments before their
results exist, so that the analysis cannot be adjusted to the outcome. It is committed to the repository
first; its commit date is the record. Anything decided later goes into a dated addendum below, also
before the run it concerns.

## Hardware

The runs use a lab workstation (NVIDIA RTX A4000 16 GB, Intel i9-14900K, 64 GB RAM, Ubuntu 22.04), not
the laptop behind the published results. Every comparison below is made between runs on the same machine.
Experiment B also re-runs the setting already published (N15_M07_F10); its difference from the laptop
results is reported as a hardware/software reproducibility check, not as a finding.

## Experiment A: AdaBN on every batch-norm network

- **Question.** WDCNN-s+AdaBN beat WDCNN-s at -5 dB under every noise spectrum (contrast T2). Does
  AdaBN help the other batch-norm networks too: the standard CNN (A1), the CNN with the fixed filter (A2),
  PAC without the filter (A3) and PAC (A4)?
- **Design.** Each AdaBN model reuses the trained weights of its base network in the same run (same
  seed, same data); the pair differs only in the batch-norm statistics, which are re-estimated on the
  unlabelled windows of each test condition. No hyperparameter is changed.
- **Protocols.** CWRU P2 (fault-size hold-out, 3 folds x 5 seeds) and Paderborn P3 (1 split x 20 seeds)
  and P4 (10 folds x 2 seeds) at N15_M07_F10; both training regimes (low-pass, mixed).
- **Test.** Paired Wilcoxon signed-rank test on macro-F1 over the (fold, seed) pairs, Holm-corrected over
  the 4 contrasts x 14 test conditions (56 tests) of the new family `adabn`, separately per protocol and
  training regime. T2 stays in the tertiary family as before. Fold-level checks (Nadeau-Bengio) as for
  the other families.
- **Expectation stated in advance.** Gains at 0 and -5 dB, little change on clean data, as for WDCNN-s.
  The result is reported whichever way it goes.

## Experiment B: Paderborn at all four operating settings

- **Question.** Do the Paderborn findings hold at the three operating settings not used so far
  (Lessmeier et al. 2016, Table 6: N09_M07_F10, N15_M01_F10, N15_M07_F04)?
- **Design.** The same protocols (P3, P4), seeds, models (all published models plus the four AdaBN models
  of experiment A), regimes and test conditions, run once per setting, each into its own results folder
  (`PAC_RESULTS_DIR`). The settings are analysed separately; they are not pooled.
- **Test.** Per setting, exactly the contrast families of the paper (primary, secondary, tertiary,
  adabn), with the same Holm correction. The cross-setting summary is descriptive: for each contrast and
  condition, at how many of the four settings it is significant and in which direction.
- **What would change the paper's conclusions.** A primary contrast that is significant in the opposite
  direction at another setting, or a network clearly above chance where none was before. Either would be
  reported in the main text.

## Reporting rules

- Every planned contrast is reported, including the null and negative ones.
- No model, hyperparameter, epoch count, condition or seed list is changed after seeing results. If a run
  fails, it is re-run with the same settings and the failure is noted.
- Numbers reach the paper only through `paper/make_paper_assets.py`.

## Candidate additions (not yet specified; each needs its own addendum before it is run)

- Another test-time adaptation method beyond AdaBN, after reading its original paper.
- A large pre-trained time-series model as a baseline, after checking its paper, licence and fit to the data.
- A third bearing dataset with several bearings per fault type, after checking its licence and structure.

## Addenda

(none yet)

## Outcome (added 30 October 2026, after the runs)

The runs were made as planned on 29-30 October 2026 (`results/lab/`, PR #14); no model, setting, seed,
condition or test was changed. They are reported in the paper, Sections VI-F (experiments A and B, Tables
XI and XII) and VI-G (the reproducibility check), including the results that do not favour the methods:
AdaBN lowered clean scores at two P3 settings, and one primary contrast (PAC-1DCNN against Env-RF in P3 at
N15_M07_F04) is significant in the opposite direction to the published setting. The lab workstation
installed newer libraries than the laptop; the scikit-learn version changes the random forests' scores
(`lab/sklearn_version_check.py`), which the paper reports.
