# Lab workstation runs

The experiments of `paper/review/ANALYSIS_PLAN_2026-10-28.md`, run on a lab workstation (Ubuntu 22.04,
NVIDIA RTX A4000 16 GB, Intel i9-14900K, 64 GB RAM). The plan was committed before any of these runs; do not
change models, epochs, seeds, conditions or tests after seeing results. Anything new needs a dated addendum
to the plan first.

## Setup

```bash
git clone https://github.com/Vaibhav8075/-Physics-Augmented-1D-CNN.git ~/pac
cd ~/pac && git checkout feat/lab-experiments
git config user.name Vaibhav8075 && git config user.email vibhugoel407@gmail.com   # this repo only
bash lab/setup_lab.sh
```

## Runs

The published results in `results/` came from the laptop and are never overwritten: every run writes to its
own folder through `PAC_RESULTS_DIR`. All runs use the default model list, which includes the AdaBN models.
Inside `~/pac`, with `source .venv/bin/activate`:

```bash
PAC_RESULTS_DIR=results/lab/cwru nohup python run_robustness_study.py > logs/lab_cwru.log 2>&1 &
for s in N15_M07_F10 N09_M07_F10 N15_M01_F10 N15_M07_F04; do
  PAC_RESULTS_DIR=results/lab/pu_$s nohup python run_paderborn_study.py --settings $s > logs/lab_pu_$s.log 2>&1 &
done
```

Start the CWRU run first and check `nvidia-smi` and `free -g` after a few minutes; add the Paderborn runs one
at a time while GPU memory and RAM stay comfortable. Follow progress with `tail -f logs/lab_<name>.log`. On the
laptop a full CWRU study took about 2.5 h and a full Paderborn study about 6 h.

The CWRU run and the N15_M07_F10 run repeat published experiments on different hardware; their differences
from `results/` are a reproducibility check, not findings.

## When the runs finish

1. Check that each log ends without a traceback and each folder holds its `*_metrics.json` and report.
2. On a branch `results/lab-runs` from `feat/lab-experiments`, commit each run's folder separately
   (`results(lab): add the CWRU P2 run`, ...), push, and open a pull request into `main` that lists what ran,
   on which machine, the run times and any failure. The repository owner reviews and merges it.

## Tuning study (planned 30 October 2026)

`paper/review/ANALYSIS_PLAN_2026-10-30_tuning.md` fixes the design before the run. Two runs, side by side, from
the branch that adds `run_tuning_study.py`:

```bash
mkdir -p logs
nohup python run_tuning_study.py --protocols p4 > logs/lab_tuning_p4.log 2>&1 &
nohup python run_tuning_study.py --protocols p2 > logs/lab_tuning_p2.log 2>&1 &
```

Results go to `results/tuning/{p2,p4}_metrics.json`. Each network trains 3 selection runs of 30 epochs and two
final models per fold and seed, roughly six times the network training of one main study per protocol and
regime; measure the time of the first fold before estimating the rest. When both finish, commit each file
separately on a branch `results/lab-tuning` and open a pull request into `main`; do not merge it.

## TENT study (planned 30 October 2026)

`paper/review/ANALYSIS_PLAN_2026-10-30_tent.md` fixes the design before the run: the five batch-norm networks
without adaptation, with AdaBN and with TENT (the three variants of a network share its trained weights), in
P2 and at all four Paderborn settings. Start only when the GPU is free (`nvidia-smi` shows no other training),
from the branch that adds TENT:

```bash
mkdir -p logs
M="baseline baseline_hp no_residual physics wdcnn"
M="$M $(for m in $M; do echo -n "${m}_adabn ${m}_tent "; done)"
PAC_RESULTS_DIR=results/lab_tent/cwru nohup python run_robustness_study.py --models $M > logs/lab_tent_cwru.log 2>&1 &
for s in N15_M07_F10 N09_M07_F10 N15_M01_F10 N15_M07_F04; do
  PAC_RESULTS_DIR=results/lab_tent/pu_$s nohup python run_paderborn_study.py --settings $s --models $M \
    > logs/lab_tent_pu_$s.log 2>&1 &
done
```

As for the AdaBN runs, add the Paderborn runs one at a time while GPU memory and RAM stay comfortable. Only the
five base networks are trained, and TENT adds one pass over each test condition, so each run should take less
time than the matching lab AdaBN run; measure the first fold before estimating the rest. When all five finish,
commit each folder separately on a branch `results/lab-tent` and open a pull request into `main`; do not merge it.
