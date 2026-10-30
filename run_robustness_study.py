"""
Robustness study under a fault-size (bearing-wise) split.

Why: in CWRU each faulty bearing is recorded at all four loads, so splitting by
load still puts the same physical bearing in train and test (Abburi et al. 2023;
Vieira et al., MSSP 2026). Here every fold holds out one defect size, i.e. a
different set of physical bearings, following the fault-condition hold-out of
Rosa et al. (arXiv 2407.14625). CWRU has a single healthy bearing, so the
Normal class cannot be separated by bearing; it is split by time (first 80% of
each recording to train, last 20% to test). This residual leakage affects the
Normal class only and is reported as a limitation.

Questions tested:
  Q1  Does the fixed residual (high-pass) filter improve low-SNR robustness,
      at two model capacities (baseline vs baseline+filter; PAC w/o filter vs PAC)?
  Q2  Does any gain depend on the noise spectrum? Test noise is low-pass
      (the original impairment), white, or high-pass coloured.
  Q3  Does it survive training on mixed noise spectra instead of low-pass only?
  Q4  How do the models compare with a WDCNN-style CNN and an envelope-spectrum
      Random Forest (classical baseline)?
Secondary questions (added models, separate Holm family):
  S1  Does a learnable front end of the same form beat the fixed one?
  S2  Does PAC-1DCNN's single residual-only stream (best model under leave-one-load-out)
      beat the full model once bearings are held out?
  S3  Do bearing-kinematics features (fault frequencies x shaft speed) transfer better
      than generic spectral features, with the same Random Forest?
Tertiary questions (models added after those, a third Holm family):
  T1  Does a pre-trained ResNet-18 on spectrograms, the strongest network in the fault-size
      benchmark of Hendriks et al. (MSSP 2022), generalise better than the WDCNN-style CNN?
  T2  Does AdaBN, WDCNN's re-estimation of batch-norm statistics on the unlabelled test
      windows, help the WDCNN-style CNN on unseen defect sizes?
AdaBN questions (planned in paper/review/ANALYSIS_PLAN_2026-10-28.md before they were run, own family):
  A1-A4  Does AdaBN help the other batch-norm networks too (standard CNN, CNN + fixed filter,
         PAC w/o filter, PAC)? An AdaBN model whose base network is in the same run reuses the base's
         trained weights, so each pair differs only in the test-time batch-norm statistics.
TENT questions (planned in paper/review/ANALYSIS_PLAN_2026-10-30_tent.md before they were run):
  E1-E5   Does TENT, test-time entropy minimisation over the batch-norm scale and shift (Wang et al.,
          ICLR 2021), beat AdaBN on each batch-norm network (family tent)?
  E6-E10  Does TENT beat no adaptation (family tent-base)? TENT models share their base's weights too.
Paired Wilcoxon tests over (fold, seed) pairs, Holm-corrected within each training
regime and contrast family (primary Q1-Q4, secondary S1-S3, tertiary T1-T2, adabn A1-A4, tent E1-E5,
tent-base E6-E10) over all its contrasts and test conditions. --add-models trains only the given models and merges them
into the saved results (same protocol; the test noise depends only on fold and condition).
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import scipy.signal
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier

import config
from common import (set_seed, make_loaders, train_model, predict_logits, classification_metrics,
                    add_real_world_impairments, adapt_batchnorm, tent_predict, epoch_logger, NOISE_SPECTRA)
from models import Baseline1DCNN, WideKernelCNN, PhysicsAugmentedCalibratedCNN, SpectrogramResNet
from kinematic_features import kinematic_features, CWRU_DE_ORDERS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OUT_JSON = os.path.join(config.RESULTS_DIR, "robustness_metrics.json")
FAULT_SIZES = [7, 14, 21]
TEST_SNR_DB = [10.0, 5.0, 0.0, -5.0]
NORMAL_TRAIN_FRACTION = 0.8
REGIMES = {
    "lowpass": {**config.IMPAIRMENTS["train"], "spectrum": "lowpass"},
    "mixed": {**config.IMPAIRMENTS["train"], "spectrum": "mixed"},
}
MODEL_SPECS = {
    "baseline": ("Standard 1D-CNN", lambda: Baseline1DCNN()),
    "baseline_hp": ("Standard 1D-CNN + fixed filter", lambda: Baseline1DCNN(highpass_input=True)),
    "no_residual": ("PAC w/o fixed filter", lambda: PhysicsAugmentedCalibratedCNN(use_residual_filter=False)),
    "physics": ("PAC-1DCNN (full)", lambda: PhysicsAugmentedCalibratedCNN()),
    "wdcnn": ("WDCNN-style wide-kernel CNN", lambda: WideKernelCNN()),
    "rf": ("Envelope spectrum + Random Forest", None),
    "baseline_lhp": ("Standard 1D-CNN + learnable filter",
                     lambda: Baseline1DCNN(highpass_input=True, learnable_highpass=True)),
    "no_dual": ("PAC single residual stream", lambda: PhysicsAugmentedCalibratedCNN(use_dual_stream=False)),
    "kin": ("Kinematic envelope features + Random Forest", None),
    "resnet2d": ("Pre-trained ResNet-18 on spectrograms", lambda: SpectrogramResNet()),
    "wdcnn_adabn": ("WDCNN-style CNN + AdaBN", lambda: WideKernelCNN()),
    "baseline_adabn": ("Standard 1D-CNN + AdaBN", lambda: Baseline1DCNN()),
    "baseline_hp_adabn": ("Standard 1D-CNN + fixed filter + AdaBN", lambda: Baseline1DCNN(highpass_input=True)),
    "no_residual_adabn": ("PAC w/o fixed filter + AdaBN",
                          lambda: PhysicsAugmentedCalibratedCNN(use_residual_filter=False)),
    "physics_adabn": ("PAC-1DCNN (full) + AdaBN", lambda: PhysicsAugmentedCalibratedCNN()),
    "wdcnn_tent": ("WDCNN-style CNN + TENT", lambda: WideKernelCNN()),
    "baseline_tent": ("Standard 1D-CNN + TENT", lambda: Baseline1DCNN()),
    "baseline_hp_tent": ("Standard 1D-CNN + fixed filter + TENT", lambda: Baseline1DCNN(highpass_input=True)),
    "no_residual_tent": ("PAC w/o fixed filter + TENT",
                         lambda: PhysicsAugmentedCalibratedCNN(use_residual_filter=False)),
    "physics_tent": ("PAC-1DCNN (full) + TENT", lambda: PhysicsAugmentedCalibratedCNN()),
}
CLASSICAL = ("rf", "kin")  # feature-based models, trained with train_rf
# AdaBN model -> its base network. Batch-norm statistics are re-estimated on each test condition's
# windows. If the base is in the same run, the AdaBN model shares its trained weights.
ADABN = {"wdcnn_adabn": "wdcnn", "baseline_adabn": "baseline", "baseline_hp_adabn": "baseline_hp",
         "no_residual_adabn": "no_residual", "physics_adabn": "physics"}
# TENT model -> its base network (paper/review/ANALYSIS_PLAN_2026-10-30_tent.md): entropy minimisation on
# each test condition's windows, starting from the base's trained weights, which it shares in the same run.
TENT = {"wdcnn_tent": "wdcnn", "baseline_tent": "baseline", "baseline_hp_tent": "baseline_hp",
        "no_residual_tent": "no_residual", "physics_tent": "physics"}
BASE = {**ADABN, **TENT}


def shares_weights(key, nn_keys):
    """True for an AdaBN or TENT model whose base network is trained in the same run."""
    return BASE.get(key) in nn_keys
# (a, b, question, family): effect = mean(a - b); positive = a better. Holm runs per regime and family.
CONTRASTS = [
    ("baseline_hp", "baseline", "Q1 filter at baseline capacity", "primary"),
    ("physics", "no_residual", "Q1 filter at PAC capacity", "primary"),
    ("physics", "baseline", "PAC vs standard CNN", "primary"),
    ("physics", "wdcnn", "PAC vs WDCNN-style", "primary"),
    ("physics", "rf", "PAC vs classical RF", "primary"),
    ("baseline_lhp", "baseline_hp", "S1 learnable vs fixed filter", "secondary"),
    ("no_dual", "physics", "S2 single residual stream vs PAC", "secondary"),
    ("kin", "rf", "S3 kinematic vs spectral features", "secondary"),
    ("resnet2d", "wdcnn", "T1 pre-trained 2D ResNet vs WDCNN-style", "tertiary"),
    ("wdcnn_adabn", "wdcnn", "T2 AdaBN vs WDCNN-style", "tertiary"),
    ("baseline_adabn", "baseline", "A1 AdaBN vs standard CNN", "adabn"),
    ("baseline_hp_adabn", "baseline_hp", "A2 AdaBN vs CNN + fixed filter", "adabn"),
    ("no_residual_adabn", "no_residual", "A3 AdaBN vs PAC w/o filter", "adabn"),
    ("physics_adabn", "physics", "A4 AdaBN vs PAC", "adabn"),
    ("baseline_tent", "baseline_adabn", "E1 TENT vs AdaBN, standard CNN", "tent"),
    ("baseline_hp_tent", "baseline_hp_adabn", "E2 TENT vs AdaBN, CNN + fixed filter", "tent"),
    ("no_residual_tent", "no_residual_adabn", "E3 TENT vs AdaBN, PAC w/o filter", "tent"),
    ("physics_tent", "physics_adabn", "E4 TENT vs AdaBN, PAC", "tent"),
    ("wdcnn_tent", "wdcnn_adabn", "E5 TENT vs AdaBN, WDCNN-style", "tent"),
    ("baseline_tent", "baseline", "E6 TENT vs standard CNN", "tent-base"),
    ("baseline_hp_tent", "baseline_hp", "E7 TENT vs CNN + fixed filter", "tent-base"),
    ("no_residual_tent", "no_residual", "E8 TENT vs PAC w/o filter", "tent-base"),
    ("physics_tent", "physics", "E9 TENT vs PAC", "tent-base"),
    ("wdcnn_tent", "wdcnn", "E10 TENT vs WDCNN-style", "tent-base"),
]
METRICS = ["macro_f1", "accuracy", "false_alarm_rate", "missed_fault_rate", "ece"]
# Plus the mean F1 of the three fault classes: the healthy class leaks through the time split (one healthy bearing)
CWRU_METRICS = METRICS + ["fault_f1"]


# -------------------------------------------------------------
# Data
# -------------------------------------------------------------
def load_all():
    parts = [dict(np.load(os.path.join(config.PROCESSED_DIR, f"load{l}.npz"))) for l in config.ALL_LOADS]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "y", "size", "pos", "rpm")}
    data["load"] = np.concatenate([np.full(len(p["y"]), l) for l, p in zip(config.ALL_LOADS, parts)])
    return data


def fold_masks(data, held_out_size):
    normal = data["size"] == 0
    gap = 0.01  # >= one window length at stride 256 for every Normal recording
    train = (~normal & (data["size"] != held_out_size)) | (normal & (data["pos"] < NORMAL_TRAIN_FRACTION - gap))
    test = (~normal & (data["size"] == held_out_size)) | (normal & (data["pos"] >= NORMAL_TRAIN_FRACTION))
    return train, test


def test_conditions():
    conds = [("clean", None)]
    for spec in NOISE_SPECTRA:
        for snr in TEST_SNR_DB:
            conds.append((f"{spec}@{snr:g}dB", dict(snr_db=snr, drift_prob=0.0, impulse_prob=0.0, spectrum=spec)))
    t = config.IMPAIRMENTS["test"]
    conds.append(("drift+spikes", dict(snr_db=None, drift_prob=t["drift_prob"], impulse_prob=t["impulse_prob"])))
    return conds


def impair_fixed(X, seed, spectrum="lowpass", **params):
    """Fixed-seed impairments; spectrum="mixed" draws one spectrum per window."""
    rng = np.random.default_rng(seed)
    specs = rng.choice(NOISE_SPECTRA, size=len(X)) if spectrum == "mixed" else [spectrum] * len(X)
    return np.stack([add_real_world_impairments(x, rng=rng, spectrum=s, **params)
                     for x, s in zip(X, specs)]).astype(np.float32)


# -------------------------------------------------------------
# Classical baseline: band spectrum + envelope spectrum features
# -------------------------------------------------------------
def spectral_features(X, fs=config.SAMPLING_RATE_HZ, env_max_hz=610.0):
    """Per channel: log band energies of the spectrum (64 equal bands up to Nyquist) and of the
    Hilbert envelope spectrum up to ~env_max_hz (at 12 kHz / 1024 samples: bins 1-52, ~12-610 Hz)."""
    L = X.shape[-1]
    win = np.hanning(L).astype(np.float32)
    spec = np.abs(np.fft.rfft(X * win, axis=-1))[..., :L // 2]
    bands = np.log1p(spec.reshape(*spec.shape[:-1], 64, L // 128).mean(-1))
    env = np.abs(scipy.signal.hilbert(X, axis=-1))
    env -= env.mean(-1, keepdims=True)
    n_env = int(round(env_max_hz / (fs / L)))
    env_spec = np.log1p(np.abs(np.fft.rfft(env * win, axis=-1))[..., 1:n_env + 1])
    return np.concatenate([bands, env_spec], axis=-1).reshape(len(X), -1).astype(np.float32)


def cwru_featurizer(key, shaft_hz):
    """Feature function of a classical model; shaft_hz: shaft frequency of each window."""
    if key == "rf":
        return lambda X: spectral_features(X)
    return lambda X: kinematic_features(X, shaft_hz, CWRU_DE_ORDERS, config.SAMPLING_RATE_HZ)


def train_rf(X_train, y_train, impairments, seed, copies=2, fs=config.SAMPLING_RATE_HZ, featurize=None):
    """Random Forest on features of `copies` impaired copies of the training windows
    (Env-RF by default; pass featurize for other feature sets, e.g. kinematic features)."""
    featurize = featurize or (lambda X: spectral_features(X, fs=fs))
    feats, labels = [], []
    for c in range(copies):
        Xi = impair_fixed(X_train, seed * 100 + c, **impairments)
        feats.append(featurize(Xi))
        labels.append(y_train)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed)
    return rf.fit(np.concatenate(feats), np.concatenate(labels))


# -------------------------------------------------------------
# Experiment
# -------------------------------------------------------------
def score(probs, y):
    m = classification_metrics(probs, y)
    preds = probs.argmax(1)
    k = probs.shape[1]
    m["recall_per_class"] = [float((preds[y == c] == c).mean() * 100.0) for c in range(k)]
    m["confusion"] = np.bincount(y * k + preds, minlength=k * k).reshape(k, k).tolist()  # rows: true class
    return {key: m[key] for key in CWRU_METRICS + ["recall_per_class", "confusion"]}


def run(seeds, epochs, regimes, model_keys, folds=FAULT_SIZES, resume=False, add_models=False):
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    data = load_all()
    conds = test_conditions()
    results = {"protocol": {
        "split": "fault-size hold-out (one of 0.007/0.014/0.021 in. per fold, all loads); "
                 f"Normal split by time at {NORMAL_TRAIN_FRACTION:.0%} with a 1% gap",
        "seeds": seeds, "epochs": epochs, "regimes": {r: REGIMES[r] for r in regimes},
        "test_conditions": [c for c, _ in conds], "model_selection": "final epoch",
        "calibration": "none (uncalibrated softmax; ECE reported)",
        "test_noise_seed_base": config.BENCHMARK_NOISE_SEED,
    }, "runs": []}

    if (resume or add_models) and os.path.exists(OUT_JSON):
        # Keep saved runs (other folds, or other models), but only if they used the same protocol
        with open(OUT_JSON, encoding="utf-8") as fh:
            saved = json.load(fh)
        if saved["protocol"] != results["protocol"]:
            raise SystemExit(f"--resume/--add-models: protocol in {OUT_JSON} differs from this run; refusing to merge.")
        if add_models:  # rerun the listed folds for the given models only, replacing earlier runs of them
            results["runs"] = [r for r in saved["runs"]
                               if r["model"] not in model_keys or r["held_out_size"] not in folds]
            print(f"Adding models {model_keys} to {len(results['runs'])} saved runs")
        else:
            results["runs"] = [r for r in saved["runs"] if r["held_out_size"] not in folds]
            kept = sorted({r["held_out_size"] for r in results["runs"]})
            print(f"Resuming: keeping {len(results['runs'])} saved runs from folds {kept}, running folds {folds}")
    elif add_models:
        raise SystemExit(f"--add-models needs saved results in {OUT_JSON}")

    nn_keys = [k for k in model_keys if k not in CLASSICAL]
    total = len(folds) * len(seeds) * len(regimes) * len(model_keys)
    done, t0 = 0, time.time()
    for held_out in folds:
        tr, te = fold_masks(data, held_out)
        X_tr, y_tr, X_te, y_te = data["X"][tr], data["y"][tr], data["X"][te], data["y"][te]
        shaft_tr, shaft_te = data["rpm"][tr] / 60.0, data["rpm"][te] / 60.0
        print(f"\n=== Fold: hold out {held_out / 1000:.3f} in. | train {len(y_tr)} "
              f"{np.bincount(y_tr, minlength=4).tolist()} | test {len(y_te)} {np.bincount(y_te, minlength=4).tolist()} ===",
              flush=True)

        trained = {}  # (regime, seed, network) -> model on device
        for regime in regimes:
            for seed in seeds:
                for key in nn_keys:
                    if shares_weights(key, nn_keys):
                        done += 1
                        continue
                    set_seed(seed)
                    loader, _ = make_loaders(X_tr, y_tr, X_tr[:1], y_tr[:1], seed)
                    trained[(regime, seed, key)] = train_model(MODEL_SPECS[key][1](), loader, None, y_tr,
                                                               epochs=epochs, verbose=False,
                                                               impairments=REGIMES[regime], seed=seed,
                                                               on_epoch_end=epoch_logger(
                                                                   f"{key} {regime} seed {seed}", epochs))
                    done += 1
                    eta = (time.time() - t0) / done * (total - done) / 60
                    print(f"[{done}/{total}] {held_out:02d} {regime:<7} seed {seed} {key:<12} trained | "
                          f"ETA {eta:.0f} min", flush=True)
                for key in nn_keys:
                    if shares_weights(key, nn_keys):
                        trained[(regime, seed, key)] = trained[(regime, seed, BASE[key])]

        classical = [k for k in CLASSICAL if k in model_keys]
        records = {(r, s, k): {"held_out_size": held_out, "regime": r, "seed": s, "model": k, "test": {}}
                   for r in regimes for s in seeds for k in model_keys}
        test_feats = {key: {} for key in classical}  # features of every test condition, for the forests
        for ci, (name, params) in enumerate(conds):
            X_c = X_te if params is None else impair_fixed(X_te, config.BENCHMARK_NOISE_SEED + 100 * held_out + ci,
                                                           **params)
            for key in classical:
                test_feats[key][name] = cwru_featurizer(key, shaft_te)(X_c)
            for k, model in trained.items():
                if k[2] in TENT:
                    probs = tent_predict(model, X_c, seed=k[1])
                else:
                    if k[2] in ADABN:
                        model = adapt_batchnorm(model, X_c)
                    probs = F.softmax(predict_logits(model, X_c, calibrated=False), dim=1).numpy()
                records[k]["test"][name] = score(probs, y_te)
            print(f"  evaluated {name:<16} | macro-F1 " + " ".join(
                f"{m}={np.mean([records[(r, s, m)]['test'][name]['macro_f1'] for r in regimes for s in seeds]):.1f}"
                for m in nn_keys), flush=True)
            del X_c
        del trained
        torch.cuda.empty_cache()

        # Random forests one at a time (each holds 300 fully grown trees), scored on the same test inputs
        for key in classical:
            for regime in regimes:
                for seed in seeds:
                    rf = train_rf(X_tr, y_tr, REGIMES[regime], seed, featurize=cwru_featurizer(key, shaft_tr))
                    for name, feats in test_feats[key].items():
                        records[(regime, seed, key)]["test"][name] = score(rf.predict_proba(feats), y_te)
                    del rf
                    done += 1
            print(f"  {key:<4} clean macro-F1 {np.mean([records[(r, s, key)]['test']['clean']['macro_f1'] for r in regimes for s in seeds]):.1f}",
                  flush=True)
        del test_feats
        results["runs"].extend(records.values())
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f)

    summarize(results)


# -------------------------------------------------------------
# Statistics & reporting
# -------------------------------------------------------------
def values(results, regime, model, cond, metric="macro_f1"):
    rows = sorted((r for r in results["runs"] if r["regime"] == regime and r["model"] == model),
                  key=lambda r: (r["held_out_size"], r["seed"]))
    return np.array([r["test"][cond][metric] for r in rows])


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def contrast_rows(vals, models, conds, contrasts=None):
    """Paired Wilcoxon test for every contrast and condition; Holm within each contrast family.
    vals(model, condition) -> paired per-run values."""
    rows = []
    for a, b, label, family in contrasts or CONTRASTS:
        if a not in models or b not in models:
            continue
        for c in conds:
            va, vb = vals(a, c), vals(b, c)
            d = va - vb
            p = 1.0 if np.allclose(d, 0) else float(wilcoxon(va, vb).pvalue)
            rows.append({"a": a, "b": b, "question": label, "family": family, "condition": c,
                         "delta": float(d.mean()), "a_wins": int((d > 0).sum()), "n": len(d), "p": p})
    for family in sorted({r["family"] for r in rows}):
        fam = [r for r in rows if r["family"] == family]
        for row, p_adj in zip(fam, holm(np.array([r["p"] for r in fam]))):
            row["p_holm"] = float(p_adj)
    return rows


def summarize(results):
    regimes = list(results["protocol"]["regimes"])
    conds = results["protocol"]["test_conditions"]
    models = [k for k in MODEL_SPECS if any(r["model"] == k for r in results["runs"])]
    summary = {"means": {}, "contrasts": {}}
    for regime in regimes:
        summary["means"][regime] = {
            m: {c: {met: {"mean": float(values(results, regime, m, c, met).mean()),
                          "std": float(values(results, regime, m, c, met).std(ddof=1))}
                    for met in CWRU_METRICS} for c in conds} for m in models}
        summary["contrasts"][regime] = contrast_rows(lambda m, c: values(results, regime, m, c), models, conds)
    results["summary"] = summary
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    plot(summary, regimes, models, conds)
    write_report(results, summary, regimes, models, conds)


def plot(summary, regimes, models, conds):
    colors = {"baseline": "#64748b", "baseline_hp": "#38bdf8", "no_residual": "#ef4444",
              "physics": "#059669", "wdcnn": "#a855f7", "rf": "#f59e0b",
              "baseline_lhp": "#1d4ed8", "no_dual": "#84cc16", "kin": "#b45309",
              "resnet2d": "#0f766e", "wdcnn_adabn": "#db2777", "baseline_adabn": "#334155",
              "baseline_hp_adabn": "#0369a1", "no_residual_adabn": "#991b1b", "physics_adabn": "#065f46",
              "wdcnn_tent": "#f472b6", "baseline_tent": "#94a3b8", "baseline_hp_tent": "#7dd3fc",
              "no_residual_tent": "#fca5a5", "physics_tent": "#6ee7b7"}
    fig, axes = plt.subplots(len(regimes), len(NOISE_SPECTRA), figsize=(16, 4.3 * len(regimes)), squeeze=False)
    x_labels = ["clean"] + [f"{s:g}" for s in TEST_SNR_DB]
    for i, regime in enumerate(regimes):
        for j, spec in enumerate(NOISE_SPECTRA):
            ax = axes[i, j]
            cs = ["clean"] + [f"{spec}@{s:g}dB" for s in TEST_SNR_DB]
            for m in models:
                mean = np.array([summary["means"][regime][m][c]["macro_f1"]["mean"] for c in cs])
                std = np.array([summary["means"][regime][m][c]["macro_f1"]["std"] for c in cs])
                ax.plot(range(len(cs)), mean, marker="o", color=colors[m], label=MODEL_SPECS[m][0],
                        linewidth=2.4 if m == "physics" else 1.4)
                ax.fill_between(range(len(cs)), mean - std, mean + std, color=colors[m], alpha=0.10)
            ax.set_xticks(range(len(cs)), x_labels)
            ax.set_ylim(0, 102)
            ax.set_xlabel("Test SNR (dB)")
            ax.set_ylabel("Macro-F1 (%)")
            ax.set_title(f"train: {regime} noise | test: {spec} noise", fontweight="bold", fontsize=10)
            ax.grid(True, linestyle="--", alpha=0.5)
    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    plt.tight_layout()
    path = os.path.join(config.RESULTS_DIR, "robustness_noise_spectra.png")
    plt.savefig(path, dpi=180)
    plt.close()
    print(f"[SAVED] {path}")


def write_report(results, summary, regimes, models, conds):
    proto = results["protocol"]
    n = len(FAULT_SIZES) * len(proto["seeds"])
    path = os.path.join(config.RESULTS_DIR, "robustness_report.md")
    fmt = lambda e: f"{e['mean']:.1f} ± {e['std']:.1f}"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Robustness Study: Fault-Size Split, Noise Spectra, Stronger Baselines\n\n")
        f.write(f"Split: {proto['split']}. {proto['epochs']} epochs, final epoch kept, no calibration. "
                f"Values are mean ± std of macro-F1 (%) over {n} runs ({len(FAULT_SIZES)} folds × "
                f"{len(proto['seeds'])} seeds). Noise conditions add only coloured noise (no drift or spikes); "
                f"`drift+spikes` adds only drift and spikes at the test probabilities. "
                f"Contrasts use a paired Wilcoxon signed-rank test over the {n} (fold, seed) pairs, "
                f"Holm-corrected over all contrasts × conditions within each training regime and contrast "
                f"family (primary: Q1-Q4; secondary: S1-S3 and tertiary: T1-T2, the added models; "
                f"adabn: A1-A4, AdaBN on the other batch-norm networks; tent: E1-E5, TENT vs AdaBN; tent-base: "
                f"E6-E10, TENT vs no adaptation).\n\n"
                f"**Limitation:** CWRU has one healthy bearing, so Normal windows in train and test come from the "
                f"same recordings (split by time). The WDCNN-style network follows Table 2 of Zhang et al. "
                f"(2017) except for the input length (1024 samples); with AdaBN it is a separate model (T2).\n\n")
        for regime in regimes:
            f.write(f"## Training noise: {regime}\n\n| Model | " + " | ".join(conds) + " |\n|"
                    + " :--- |" * (len(conds) + 1) + "\n")
            for m in models:
                f.write(f"| {MODEL_SPECS[m][0]} | "
                        + " | ".join(fmt(summary["means"][regime][m][c]["macro_f1"]) for c in conds) + " |\n")
            f.write("\n### Fault-class F1 (mean F1 of inner race, ball and outer race; healthy excluded)\n\n"
                    "| Model | " + " | ".join(conds) + " |\n|" + " :--- |" * (len(conds) + 1) + "\n")
            for m in models:
                f.write(f"| {MODEL_SPECS[m][0]} | "
                        + " | ".join(fmt(summary["means"][regime][m][c]["fault_f1"]) for c in conds) + " |\n")
            f.write("\n### Contrasts (macro-F1 difference a − b; significant after Holm correction in bold)\n\n"
                    "| Contrast | " + " | ".join(conds) + " |\n|" + " :--- |" * (len(conds) + 1) + "\n")
            rows = summary["contrasts"][regime]
            for a, b, label, family in CONTRASTS:
                rs = {r["condition"]: r for r in rows if r["a"] == a and r["b"] == b}
                if not rs:
                    continue
                cells = []
                for c in conds:
                    r = rs[c]
                    cell = f"{r['delta']:+.1f} ({r['a_wins']}/{r['n']})"
                    cells.append(f"**{cell}**" if r["p_holm"] < 0.05 else cell)
                f.write(f"| {label} ({family}): {a} − {b} | " + " | ".join(cells) + " |\n")
            f.write("\nCell = mean difference (runs where a > b / total).\n\n")
            if "physics" not in models:
                continue
            f.write("### Per-class recall at clean / lowpass@0dB (PAC-1DCNN)\n\n")
            for c in ("clean", "lowpass@0dB"):
                rec = np.mean([r["test"][c]["recall_per_class"] for r in results["runs"]
                               if r["regime"] == regime and r["model"] == "physics"], axis=0)
                f.write(f"- {c}: " + ", ".join(f"{name} {v:.1f}%" for name, v in zip(config.CLASS_NAMES, rec)) + "\n")
            f.write("\n")
    print(f"[SAVED] {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=config.DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--regimes", nargs="+", default=list(REGIMES), choices=list(REGIMES))
    parser.add_argument("--models", nargs="+", default=list(MODEL_SPECS), choices=list(MODEL_SPECS))
    parser.add_argument("--folds", type=int, nargs="+", default=FAULT_SIZES, choices=FAULT_SIZES,
                        help="held-out fault sizes (mils) to run")
    parser.add_argument("--resume", action="store_true",
                        help="keep saved runs for folds not listed in --folds (same protocol only)")
    parser.add_argument("--add-models", action="store_true",
                        help="train only --models on the --folds and merge them into the saved results")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        with open(OUT_JSON, encoding="utf-8") as fh:
            summarize(json.load(fh))
    else:
        run(args.seeds, args.epochs, args.regimes, args.models, args.folds, args.resume, args.add_models)
