"""
Does tuning each network's training recipe change the conclusions?
(paper/review/ANALYSIS_PLAN_2026-10-30_tuning.md, written before this study was run.)

All networks of the main studies share one recipe (learning rate 1e-3, 15 epochs). Here, for every outer fold
and seed, each primary network's learning rate (3e-4, 1e-3, 3e-3) and epoch count (15, 30) are chosen on an
inner validation split made of training data only:
  P2  the training defect size that comes first in FAULT_SIZES is the inner validation fault set; Normal
      windows are split by time (inner train before 0.60 of each recording, inner validation 0.61-0.79);
  P4  the last of the three training bearings of each class is the inner validation bearing.
One 30-epoch run per learning rate is scored on the inner validation windows after epochs 15 and 30 (mean
macro-F1 over clean windows and windows impaired like the training data), the best of the six recipes is
retrained on the whole training set, and tested on the usual conditions. The default recipe is retrained in
the same run, so tuned and default models come from the same machine. Mixed training regime only.

Contrasts (Holm within each family and protocol): tuning (each network tuned - default) and
tuned-primary (the primary contrasts among networks, all tuned).
Writes results/tuning/{p2,p4}_metrics.json.   Usage: python run_tuning_study.py --protocols p2 p4
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import config
from common import set_seed, make_loaders, train_model, predict_logits, epoch_logger
from run_robustness_study import (REGIMES, FAULT_SIZES, NORMAL_TRAIN_FRACTION, MODEL_SPECS as CWRU_SPECS,
                                  load_all, fold_masks, test_conditions, impair_fixed, score, contrast_rows)
import run_paderborn_study as pu

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = os.path.join(config.RESULTS_DIR, "tuning")
NETWORKS = ["baseline", "baseline_hp", "no_residual", "physics", "wdcnn"]
LRS = [3e-4, 1e-3, 3e-3]
EPOCH_CHOICES = [15, 30]
DEFAULT = (config.LR, config.EPOCHS)
REGIME = "mixed"
VAL_SEED = 4242
CONTRASTS = ([(f"{m}_tuned", m, f"tuned vs default: {m}", "tuning") for m in NETWORKS] +
             [("baseline_hp_tuned", "baseline_tuned", "filter at baseline capacity (tuned)", "tuned-primary"),
              ("physics_tuned", "no_residual_tuned", "filter at PAC capacity (tuned)", "tuned-primary"),
              ("physics_tuned", "baseline_tuned", "PAC vs standard CNN (tuned)", "tuned-primary"),
              ("physics_tuned", "wdcnn_tuned", "PAC vs WDCNN-style (tuned)", "tuned-primary")])


def select_recipe(build, X_in, y_in, X_val, y_val, seed, label):
    """Six recipes from three 30-epoch runs; returns (lr, epochs) with the best inner validation score."""
    X_noisy = impair_fixed(X_val, VAL_SEED, **REGIMES[REGIME])
    scores = {}
    for lr in LRS:
        def check(epoch, model, loss, lr=lr):
            if epoch + 1 in EPOCH_CHOICES:
                f1 = [score(F.softmax(predict_logits(model, X, calibrated=False), 1).numpy(), y_val)["macro_f1"]
                      for X in (X_val, X_noisy)]
                scores[(lr, epoch + 1)] = float(np.mean(f1))
                print(f"    {label} lr {lr:g} epoch {epoch + 1}: inner validation {scores[(lr, epoch + 1)]:.1f}", flush=True)
        set_seed(seed)
        loader, _ = make_loaders(X_in, y_in, X_in[:1], y_in[:1], seed)
        train_model(build(), loader, None, y_in, epochs=max(EPOCH_CHOICES), lr=lr, verbose=False,
                    impairments=REGIMES[REGIME], seed=seed, on_epoch_end=check)
    best = max(scores, key=scores.get)
    return best, scores


def run_split(specs, X_tr, y_tr, X_in, y_in, X_val, y_val, X_te, y_te, conds, noise_seed, seed, tag, scorer):
    """Trains each network with the default and the tuned recipe; returns run records."""
    records = []
    for key in NETWORKS:
        build = specs[key][1]
        best, scores = select_recipe(build, X_in, y_in, X_val, y_val, seed, f"{tag} {key}")
        models = {}
        for name, (lr, epochs) in ((key, DEFAULT), (f"{key}_tuned", best)):
            set_seed(seed)
            loader, _ = make_loaders(X_tr, y_tr, X_tr[:1], y_tr[:1], seed)
            models[name] = train_model(build(), loader, None, y_tr, epochs=epochs, lr=lr, verbose=False,
                                       impairments=REGIMES[REGIME], seed=seed,
                                       on_epoch_end=epoch_logger(f"{tag} {name} lr {lr:g}", epochs))
        for name, model in models.items():
            rec = {"model": name, "seed": seed, "regime": REGIME, "test": {},
                   "recipe": {"lr": best[0] if name.endswith("_tuned") else DEFAULT[0],
                              "epochs": best[1] if name.endswith("_tuned") else DEFAULT[1]},
                   "inner_scores": {f"{lr:g}/{e}": v for (lr, e), v in scores.items()}}
            for ci, (cname, params) in enumerate(conds):
                X_c = X_te if params is None else impair_fixed(X_te, noise_seed + ci, **params)
                rec["test"][cname] = scorer(F.softmax(predict_logits(model, X_c, calibrated=False), 1).numpy())
            records.append(rec)
        del models
        torch.cuda.empty_cache()
    return records


def p2(seeds, max_folds=None):
    data = load_all()
    conds = test_conditions()
    runs = []
    for held_out in FAULT_SIZES[:max_folds]:
        tr, te = fold_masks(data, held_out)
        inner_val_size = [s for s in FAULT_SIZES if s != held_out][0]
        normal = data["size"] == 0
        val = tr & ((~normal & (data["size"] == inner_val_size)) | (normal & (data["pos"] >= 0.61)))
        inner = tr & ~val & (~normal | (data["pos"] < 0.60))
        for seed in seeds:
            for r in run_split(CWRU_SPECS, data["X"][tr], data["y"][tr], data["X"][inner], data["y"][inner],
                               data["X"][val], data["y"][val], data["X"][te], data["y"][te], conds,
                               config.BENCHMARK_NOISE_SEED + 100 * held_out, seed, f"P2 fold {held_out} seed {seed}",
                               lambda p, y=data["y"][te]: score(p, y)):
                runs.append({"held_out_size": held_out, **r})
    return {"protocol": "p2", "fold_key": "held_out_size", "seeds": seeds, "runs": runs}


def p4(seeds, setting="N15_M07_F10", max_folds=None):
    conds = test_conditions()
    runs = []
    for fold_index, (fold_name, train_b, test_b) in enumerate(pu.folds_for("real_cv")[:max_folds]):
        inner_val_b = [train_b[2], train_b[5], train_b[8]]  # last training bearing of each class
        X_tr, y_tr, _ = pu.windows(train_b, [setting], pu.TRAIN_STRIDE)
        X_in, y_in, _ = pu.windows([b for b in train_b if b not in inner_val_b], [setting], pu.TRAIN_STRIDE)
        X_val, y_val, _ = pu.windows(inner_val_b, [setting], pu.TEST_STRIDE)
        X_te, y_te, m_te = pu.windows(test_b, [setting], pu.TEST_STRIDE)
        for seed in seeds:
            for r in run_split(pu.MODEL_SPECS, X_tr, y_tr, X_in, y_in, X_val, y_val, X_te, y_te, conds,
                               config.BENCHMARK_NOISE_SEED + 1000 * fold_index, seed, f"P4 {fold_name} seed {seed}",
                               lambda p, y=y_te, m=m_te: pu.full_score(p, y, m)):
                runs.append({"fold": fold_name, **r})
    return {"protocol": "p4", "fold_key": "fold", "setting": setting, "seeds": seeds, "runs": runs}


def summarize(res):
    conds = [c for c, _ in test_conditions()]
    models = sorted({r["model"] for r in res["runs"]})
    fk = res["fold_key"]

    def vals(m, c):
        rs = sorted((r for r in res["runs"] if r["model"] == m), key=lambda r: (str(r[fk]), r["seed"]))
        return np.array([r["test"][c]["macro_f1"] for r in rs])
    res["summary"] = {
        "means": {m: {c: {"mean": float(vals(m, c).mean()), "std": float(vals(m, c).std(ddof=1))} for c in conds}
                  for m in models},
        "contrasts": contrast_rows(vals, models, conds, CONTRASTS),
        "recipes": {m: {f"{lr:g}/{e}": sum(r["recipe"] == {"lr": lr, "epochs": e} for r in res["runs"] if r["model"] == f"{m}_tuned")
                        for lr in LRS for e in EPOCH_CHOICES} for m in NETWORKS}}
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--protocols", nargs="+", default=["p2", "p4"], choices=["p2", "p4"])
    parser.add_argument("--seeds-p2", type=int, nargs="+", default=config.DEFAULT_SEEDS)
    parser.add_argument("--seeds-p4", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-folds", type=int, default=None, help="first folds only (smoke tests)")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    for protocol in args.protocols:
        path = os.path.join(OUT_DIR, f"{protocol}_metrics.json")
        t0 = time.time()
        if args.summarize_only:
            res = json.load(open(path, encoding="utf-8"))
        else:
            res = p2(args.seeds_p2, args.max_folds) if protocol == "p2" else p4(args.seeds_p4, max_folds=args.max_folds)
            res["minutes"] = round((time.time() - t0) / 60, 1)
        res = summarize(res)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        sig = [r for r in res["summary"]["contrasts"] if r["p_holm"] < 0.05]
        print(f"[SAVED] {path}: {len(sig)} of {len(res['summary']['contrasts'])} contrasts significant after Holm")


if __name__ == "__main__":
    main()
