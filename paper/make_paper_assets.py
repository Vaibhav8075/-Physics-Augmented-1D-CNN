"""
Generates every result-dependent number, table and figure used in paper/main.tex
from the JSON/Markdown files in results/. Nothing in the paper's results is typed
by hand: in-text numbers are \\res{key} look-ups into generated/numbers.tex.
Missing inputs (e.g. Paderborn runs not finished yet) produce "TBD" entries and a
clearly labelled placeholder figure instead of values.

Usage (from the repository root):  python paper/make_paper_assets.py
"""
import os
import re
import sys
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import config  # noqa: E402
from common import noise_kernel  # noqa: E402
from run_robustness_study import holm  # noqa: E402

GEN = os.path.join("paper", "generated")
FIG = os.path.join("paper", "figures")
os.makedirs(GEN, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

NUM = {}
TBD = r"\textit{TBD}"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
COLORS = {"baseline": "#475569", "baseline_hp": "#0ea5e9", "no_residual": "#dc2626", "physics": "#059669",
          "wdcnn": "#7c3aed", "rf": "#d97706", "no_dual": "#f97316", "no_attention": "#ca8a04",
          "baseline_lhp": "#1d4ed8", "kin": "#92400e", "resnet2d": "#0f766e", "wdcnn_adabn": "#db2777"}
SHORT = {"baseline": "CNN", "baseline_hp": "CNN+HP", "no_residual": "PAC$-$HP", "physics": "PAC",
         "wdcnn": "WDCNN-s", "rf": "Env-RF", "no_dual": "PAC$-$dual", "no_attention": "PAC$-$att",
         "baseline_lhp": "CNN+LHP", "kin": "Kin-RF", "resnet2d": "ResNet-2D", "wdcnn_adabn": "WDCNN-s+AdaBN"}


def put(key, value, fmt="{:.1f}"):
    key = key.replace("_", "")  # keys are used inside \csname; model ids lose their underscores
    NUM[key] =fmt.format(value) if isinstance(value, (int, float, np.integer, np.floating)) else str(value)


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def pm(mean, std):
    return f"{mean:.1f}\\,$\\pm$\\,{std:.1f}"


def write(name, text):
    with open(os.path.join(GEN, name), "w", encoding="utf-8") as fh:
        fh.write(text)


def sgn(v):
    """Signed number in math mode, so negative values get a real minus sign."""
    return f"${v:+.1f}$"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def rel_p(p):
    """p-value with its relation, for use as $p\res{...}$ in math mode."""
    return "<0.001" if p < 0.001 else f"={p:.3f}"


# ---------------------------------------------------------------------------
# Models: parameter counts (computed, not transcribed)
# ---------------------------------------------------------------------------
def model_table():
    from models import Baseline1DCNN, WideKernelCNN, PhysicsAugmentedCalibratedCNN, SpectrogramResNet
    count = lambda m: sum(p.numel() for p in m.parameters())
    # (key, name, group, purpose, protocols, constructor(channels, classes, window length));
    # CWRU: 2 ch, 4 classes, 1024 samples; PU: 1 ch, 3 classes, 2048 samples. None = random forest.
    specs = [
        ("physics", "PAC-1DCNN (full model)", "Studied",
         "Fixed front end, two streams, attention and temperature scaling", "P1--P4",
         lambda c, k, n: PhysicsAugmentedCalibratedCNN(c, k)),
        ("no_residual", "PAC-1DCNN without the fixed front end", "Ablation",
         "Effect of the front end inside PAC-1DCNN (vs.\\ PAC)", "P1--P4",
         lambda c, k, n: PhysicsAugmentedCalibratedCNN(c, k, use_residual_filter=False)),
        ("no_dual", "PAC-1DCNN, single stream on the residual", "Ablation",
         "Effect of the raw-signal stream (vs.\\ PAC)", "P1--P4",
         lambda c, k, n: PhysicsAugmentedCalibratedCNN(c, k, use_dual_stream=False)),
        ("no_attention", "PAC-1DCNN without attention", "Ablation",
         "Effect of the attention block (vs.\\ PAC)", "P1",
         lambda c, k, n: PhysicsAugmentedCalibratedCNN(c, k, use_attention=False)),
        ("baseline", "Standard 1D-CNN (3 convolutional layers)", "Baseline",
         "Reference network without the front end", "P1--P4",
         lambda c, k, n: Baseline1DCNN(c, k)),
        ("baseline_hp", "Standard 1D-CNN with the fixed front end", "Baseline",
         "Effect of the front end at small capacity (vs.\\ CNN)", "P2--P4",
         lambda c, k, n: Baseline1DCNN(c, k, highpass_input=True)),
        ("baseline_lhp", "Standard 1D-CNN with a learnable front end", "Baseline",
         "Fixed vs.\\ learned filter taps (vs.\\ CNN+HP)", "P2--P4",
         lambda c, k, n: Baseline1DCNN(c, k, highpass_input=True, learnable_highpass=True)),
        ("wdcnn", "WDCNN-style wide-kernel CNN \\cite{zhang2017wdcnn}", "Baseline",
         "Published noise-robust 1D-CNN design", "P2--P4",
         lambda c, k, n: WideKernelCNN(c, k, input_length=n)),
        ("rf", "Envelope-spectrum random forest (300 trees)", "Baseline",
         "Classical classifier on generic spectral features", "P2--P4", None),
        ("kin", "Kinematic random forest (300 trees)", "Baseline",
         "Classical classifier on fault-frequency features", "P2--P4", None),
        ("resnet2d", "ResNet-18 on spectrograms, ImageNet-pre-trained \\cite{he2016resnet}", "Baseline",
         "Strongest network under the fault-size split of \\cite{hendriks2022cwru} (vs.\\ WDCNN-s)", "P2--P4",
         lambda c, k, n: SpectrogramResNet(c, k, pretrained=False)),
        ("wdcnn_adabn", "WDCNN-style CNN with AdaBN \\cite{li2018adabn}", "Baseline",
         "Batch-norm statistics re-estimated on the test windows, as in \\cite{zhang2017wdcnn} (vs.\\ WDCNN-s)",
         "P2--P4", lambda c, k, n: WideKernelCNN(c, k, input_length=n)),
    ]
    rows = []
    for key, name, group, purpose, protocols, make in specs:
        if make is None:
            cw = pu = "n/a$^{*}$"  # a forest has no trainable weights; its size depends on the data
        else:
            cw, pu = count(make(2, 4, 1024)), count(make(1, 3, 2048))
            put(f"params-{key}-cwru", f"{cw:,}".replace(",", "{,}"))
            put(f"params-{key}-pu", f"{pu:,}".replace(",", "{,}"))
            cw, pu = f"{cw:,}".replace(",", "{,}"), f"{pu:,}".replace(",", "{,}")
        rows.append(f"{name} & {SHORT[key]} & {group} & {purpose} & {protocols} & {cw} & {pu} \\\\")
    put("n-models", str(len(specs)))
    write("tab_models.tex", "\n".join(rows) + "\n")


# ---------------------------------------------------------------------------
# Edge / latency numbers (parsed from the measured report)
# ---------------------------------------------------------------------------
def edge_numbers():
    path = os.path.join("results", "edge_deployment_report.md")
    if not os.path.exists(path):
        return
    text = open(path, encoding="utf-8").read()
    for label, key in [("ONNX Runtime FP32", "ortfp"), ("ONNX Runtime INT8 Dynamic", "ortdyn"),
                       ("ONNX Runtime INT8 Static", "ortstatic"), ("PyTorch FP32", "torchfp")]:
        m = re.search(r"\| " + re.escape(label) + r" \| \w+ \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", text)
        if m:
            put(f"edge-{key}-kb", float(m.group(1)))
            put(f"edge-{key}-ms", float(m.group(2)), "{:.2f}")
    cpu = re.search(r"Measured on `([^`]+)`", text)
    put("edge-cpu", cpu.group(1) if cpu else TBD)


# ---------------------------------------------------------------------------
# CWRU leave-one-load-out benchmark
# ---------------------------------------------------------------------------
LOLO_SNRS = ["clean", "10dB", "5dB", "0dB", "-5dB", "-10dB"]
LOLO_MODELS = ["baseline", "physics", "no_residual", "no_dual", "no_attention"]


def lolo_vals(runs):
    """vals(model, snr, metric, cal): one value per (test load, seed) run, in a fixed order."""
    def vals(model, snr, metric="macro_f1", cal="calibrated"):
        rs = sorted((r for r in runs if r["model"] == model), key=lambda r: (r["test_load"], r["seed"]))
        return np.array([r["test"][snr][cal][metric] for r in rs])
    return vals


def lolo_tests(vals):
    """Paired Wilcoxon of PAC-1DCNN against every other P1 model at every SNR (macro-F1), Holm over all
    of them: [(model, snr, mean PAC - model, runs PAC better, n, p, Holm-adjusted p)]."""
    tests = []
    for m in LOLO_MODELS:
        if m == "physics":
            continue
        for s in LOLO_SNRS:
            a, p_ = vals(m, s), vals("physics", s)
            d = p_ - a
            p = 1.0 if np.allclose(d, 0) else float(wilcoxon(p_, a).pvalue)
            tests.append((m, s, float(d.mean()), int((d > 0).sum()), len(d), p))
    adj = holm(np.array([t[5] for t in tests]))
    return [t + (float(pa),) for t, pa in zip(tests, adj)]


def lolo():
    b = load(os.path.join("results", "benchmark_metrics.json"))
    if b is None:
        return
    runs = b["runs"]
    vals = lolo_vals(runs)

    # Holm over all contrasts (each model vs PAC) x SNR conditions
    tests = lolo_tests(vals)
    sig = {}
    for m, s, d, wins, n, p, pa in tests:
        sig[(m, s)] = pa < 0.05
        k = f"lolo-{m}-{s}"
        put(k + "-delta", sgn(d))
        put(k + "-absdelta", abs(d))
        put(k + "-wins", f"{wins}/{n}")
        put(k + "-p", fmt_p(p))
        put(k + "-pholm", fmt_p(pa))
        put(k + "-prel", rel_p(p))
        put(k + "-pholmrel", rel_p(pa))
    put("lolo-ntests", len(tests), "{:d}")
    put("lolo-nruns", len(vals("physics", "clean")), "{:d}")

    rows = []
    for m in LOLO_MODELS:
        cells = []
        for s in LOLO_SNRS:
            v = vals(m, s)
            put(f"lolo-{m}-{s}-f1", v.mean())
            cell = pm(v.mean(), v.std(ddof=1))
            if m != "physics" and sig[(m, s)]:
                cell += "$^\\dagger$"
            cells.append(cell)
        name = {"baseline": "Standard 1D-CNN", "physics": "PAC-1DCNN (full)", "no_residual": "PAC $-$ fixed HP filter",
                "no_dual": "PAC $-$ dual stream", "no_attention": "PAC $-$ attention"}[m]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    write("tab_lolo.tex", "\n".join(rows) + "\n")
    # summary values quoted in the prose (ranges over all P1 models)
    for s in LOLO_SNRS:
        means = [vals(m, s).mean() for m in LOLO_MODELS]
        put(f"lolo-{s}-f1-min", min(means))
        put(f"lolo-{s}-f1-max", max(means))
    put("lolo-nsig", sum(sig.values()), "{:d}")
    put("lolo-baseline-nsig", sum(v for (m, _), v in sig.items() if m == "baseline"), "{:d}")
    # degenerate predictions under strong noise: share of windows given the most frequent label, and the
    # macro-F1 of always predicting one class (best class, worst-case fold)
    for m in LOLO_MODELS:
        for s in ("-5dB", "-10dB"):
            share = [np.array(r["test"][s]["calibrated"]["confusion"]).sum(0).max()
                     / np.sum(r["test"][s]["calibrated"]["confusion"]) for r in runs if r["model"] == m]
            put(f"lolo-{m}-{s}-topshare", 100.0 * float(np.mean(share)))
    one_class = []
    for r in runs:
        n = np.array(r["test"]["clean"]["calibrated"]["confusion"]).sum(1)
        one_class.append(max(2 * k / (n.sum() + k) for k in n) * 100.0 / len(n))
    put("lolo-oneclass-f1-max", max(one_class))

    # calibration under LOLO
    cal_rows = []
    for m in LOLO_MODELS:
        rs = [r for r in runs if r["model"] == m]
        T = np.mean([r["temperature"] for r in rs])
        acc = np.mean([r["calib_accuracy"] for r in rs])
        put(f"lolo-{m}-T", T, "{:.2f}")
        put(f"lolo-{m}-calibacc", acc)
        cells = []
        for s in ["0dB", "-5dB"]:
            ec, eu = vals(m, s, "ece").mean(), vals(m, s, "ece", "uncalibrated").mean()
            put(f"lolo-{m}-{s}-ece-cal", ec)
            put(f"lolo-{m}-{s}-ece-uncal", eu)
            cells += [f"{eu:.1f}", f"{ec:.1f}"]
        name = {"baseline": "Standard 1D-CNN", "physics": "PAC-1DCNN", "no_residual": "PAC $-$ HP",
                "no_dual": "PAC $-$ dual", "no_attention": "PAC $-$ att."}[m]
        cal_rows.append(f"{name} & {T:.2f} & {acc:.1f} & " + " & ".join(cells) + " \\\\")
    write("tab_calibration.tex", "\n".join(cal_rows) + "\n")
    # how often temperature scaling raised ECE, per SNR, over the P1 models
    for s in ["0dB", "-5dB"]:
        change = [vals(m, s, "ece").mean() - vals(m, s, "ece", "uncalibrated").mean() for m in LOLO_MODELS]
        put(f"lolo-{s}-ece-nworse", sum(c > 0 for c in change), "{:d}")
        put(f"lolo-{s}-ece-maxabschange", max(abs(c) for c in change))
    put("lolo-nmodels", len(LOLO_MODELS), "{:d}")
    put("lolo-T-min", min(np.mean([r["temperature"] for r in runs if r["model"] == m]) for m in LOLO_MODELS), "{:.2f}")
    put("lolo-T-max", max(np.mean([r["temperature"] for r in runs if r["model"] == m]) for m in LOLO_MODELS), "{:.2f}")
    put("lolo-calibacc-min", min(np.mean([r["calib_accuracy"] for r in runs if r["model"] == m]) for m in LOLO_MODELS))

    # false alarms and missed faults under strong noise (LOLO)
    for s in ("0dB", "-5dB"):
        for m in LOLO_MODELS:
            put(f"lolo-{m}-{s}-far", vals(m, s, "false_alarm_rate").mean())
            put(f"lolo-{m}-{s}-miss", vals(m, s, "missed_fault_rate").mean())
        put(f"lolo-{s}-far-max", max(vals(m, s, "false_alarm_rate").mean() for m in LOLO_MODELS))
        put(f"lolo-{s}-miss-min", min(vals(m, s, "missed_fault_rate").mean() for m in LOLO_MODELS))
        put(f"lolo-{s}-miss-max", max(vals(m, s, "missed_fault_rate").mean() for m in LOLO_MODELS))
    return vals


# ---------------------------------------------------------------------------
# CWRU fault-size hold-out study
# ---------------------------------------------------------------------------
FS_CONDS = ["clean", "lowpass@0dB", "lowpass@-5dB", "white@0dB", "white@-5dB", "highpass@0dB", "highpass@-5dB",
            "drift+spikes"]
FS_MODELS = ["baseline", "baseline_hp", "no_residual", "physics", "wdcnn", "rf"]
CLASSICAL = ("rf", "kin")  # every other model is a network
ADDED = ("resnet2d", "wdcnn_adabn")  # tertiary family; not run in the band-limit sensitivity check
CONTRAST_LABELS = {("baseline_hp", "baseline"): "CNN+HP $-$ CNN",
                   ("physics", "no_residual"): "PAC $-$ (PAC$-$HP)",
                   ("physics", "baseline"): "PAC $-$ CNN",
                   ("physics", "wdcnn"): "PAC $-$ WDCNN-s",
                   ("physics", "rf"): "PAC $-$ Env-RF"}


def cond_key(c):
    return c.replace("@", "").replace("+", "")


SECONDARY_TABLE = {}  # protocol -> rows of tab_secondary.tex


def primary(rows):
    """Contrasts of the primary Holm family (results saved before families existed are all primary)."""
    return [r for r in rows if r.get("family", "primary") == "primary"]


# Secondary analyses (added models): (added model, reference model, label)
SECONDARY = [("baseline_lhp", "baseline_hp", "CNN+LHP $-$ CNN+HP"),
             ("no_dual", "physics", "PAC$-$dual $-$ PAC"),
             ("kin", "rf", "Kin-RF $-$ Env-RF"),
             ("resnet2d", "wdcnn", "ResNet-2D $-$ WDCNN-s"),            # tertiary family
             ("wdcnn_adabn", "wdcnn", "WDCNN-s+AdaBN $-$ WDCNN-s")]


def strong_noise_numbers(means, contrasts, regimes, conds, prefix):
    """For the conditions at 0 and -5 dB (both regimes): how often each model has the highest mean
    macro-F1, and the range of the AdaBN gain over WDCNN-s at -5 dB."""
    low = [(reg, c) for reg in regimes for c in conds if c.endswith(("@0dB", "@-5dB"))]
    put(f"{prefix}-nlow", len(low), "{:d}")
    best = [max(means[reg], key=lambda m: means[reg][m][c]["macro_f1"]["mean"]) for reg, c in low]
    for m in means[regimes[0]]:
        put(f"{prefix}-nbest-low-{m}", best.count(m), "{:d}")
    gain = [r["delta"] for reg in regimes for r in contrasts[reg]
            if (r["a"], r["b"]) == ("wdcnn_adabn", "wdcnn") and r["condition"].endswith("@-5dB")]
    if gain:
        put(f"{prefix}-adabn-gain-5dB-min", min(gain))
        put(f"{prefix}-adabn-gain-5dB-max", max(gain))


def secondary_rows(means, contrasts, regimes, conds, prefix, title):
    """Rows of the secondary-analysis table for one protocol: mean macro-F1 of each added model, with
    the difference to its reference model and the runs in which it is better (bold: significant after
    Holm within the secondary family). Also writes the matching keys."""
    rows = [f"\\multicolumn{{{len(conds) + 2}}}{{@{{}}l}}{{\\textbf{{{title}}}}} \\\\"]
    for a, b, label in SECONDARY:
        sub = [r for reg in regimes for r in contrasts[reg] if r["a"] == a and r["b"] == b]
        if not sub:
            continue
        put(f"{prefix}-sec-{a}-{b}-ntests", len(sub), "{:d}")
        sig = [r for r in sub if r["p_holm"] < 0.05]
        put(f"{prefix}-sec-{a}-{b}-nsig", len(sig), "{:d}")
        put(f"{prefix}-sec-{a}-{b}-npos", sum(r["delta"] > 0 for r in sig), "{:d}")
        for regime in regimes:
            rs = {r["condition"]: r for r in contrasts[regime] if r["a"] == a and r["b"] == b}
            cells = []
            for c in conds:
                r, m = rs[c], means[regime][a][c]["macro_f1"]["mean"]
                put(f"{prefix}-{regime}-{a}-{cond_key(c)}-f1", m)
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-delta", sgn(r["delta"]))
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-absdelta", abs(r["delta"]))
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-wins", f"{r['a_wins']}/{r['n']}")
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-pholm", fmt_p(r["p_holm"]))
                diff = f"{sgn(r['delta'])}"
                cells.append(f"{m:.1f} (\\textbf{{{diff}}})" if r["p_holm"] < 0.05 else f"{m:.1f} ({diff})")
            rows.append(f"{SHORT[a]} & {regime} & " + " & ".join(cells) + " \\\\")
    return rows


def results_table(summary_means, regimes, models, conds, prefix):
    rows = []
    for regime in regimes:
        rows.append(f"\\multicolumn{{{len(conds) + 1}}}{{l}}{{\\textit{{Training noise: {regime}}}}} \\\\")
        for m in models:
            cells = []
            for c in conds:
                e = summary_means[regime][m][c]["macro_f1"]
                put(f"{prefix}-{regime}-{m}-{cond_key(c)}-f1", e["mean"])
                cells.append(pm(e["mean"], e["std"]))
            rows.append(f"{SHORT[m]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows) + "\n"


def contrast_table(contrasts, regimes, conds, prefix):
    rows = []
    for regime in regimes:
        rows.append(f"\\multicolumn{{{len(conds) + 1}}}{{l}}{{\\textit{{Training noise: {regime}}}}} \\\\")
        for (a, b), label in CONTRAST_LABELS.items():
            rs = {r["condition"]: r for r in contrasts[regime] if r["a"] == a and r["b"] == b}
            if not rs:
                continue
            cells = []
            for c in conds:
                r = rs[c]
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-delta", sgn(r["delta"]))
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-absdelta", abs(r["delta"]))
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-wins", f"{r['a_wins']}/{r['n']}")
                put(f"{prefix}-{regime}-{a}-{b}-{cond_key(c)}-pholm", fmt_p(r["p_holm"]))
                cell = f"{sgn(r['delta'])} ({r['a_wins']}/{r['n']})"
                cells.append(f"\\textbf{{{cell}}}" if r["p_holm"] < 0.05 else cell)
            rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows) + "\n"


def fault_size():
    rb = load(os.path.join("results", "robustness_metrics.json"))
    if rb is None:
        return None
    s = rb["summary"]
    regimes = list(rb["protocol"]["regimes"])
    write("tab_faultsize.tex", results_table(s["means"], regimes, FS_MODELS, FS_CONDS, "fs"))
    write("tab_faultsize_contrasts.tex", contrast_table(s["contrasts"], regimes, FS_CONDS, "fs"))
    SECONDARY_TABLE["P2"] = secondary_rows(s["means"], s["contrasts"], regimes, FS_CONDS, "fs",
                                           "P2: fault-size hold-out (CWRU)")
    strong_noise_numbers(s["means"], s["contrasts"], regimes, FS_CONDS, "fs")

    n_tests = sum(len(primary(s["contrasts"][r])) for r in regimes)
    pac_cnn = [r for reg in regimes for r in s["contrasts"][reg] if r["a"] == "physics" and r["b"] == "baseline"]
    filt = [r for reg in regimes for r in s["contrasts"][reg]
            if (r["a"], r["b"]) in (("baseline_hp", "baseline"), ("physics", "no_residual"))]
    put("fs-ntests-per-regime", len(primary(s["contrasts"][regimes[0]])), "{:d}")
    put("fs-pac-cnn-ntests", len(pac_cnn), "{:d}")
    put("fs-pac-cnn-nsig", sum(r["p_holm"] < 0.05 for r in pac_cnn), "{:d}")
    put("fs-filter-ntests", len(filt), "{:d}")
    put("fs-filter-nsig", sum(r["p_holm"] < 0.05 for r in filt), "{:d}")
    for a, b, name in (("baseline_hp", "baseline", "cnn"), ("physics", "no_residual", "pac")):
        sub = [r for r in filt if (r["a"], r["b"]) == (a, b)]
        put(f"fs-filter-{name}-ntests", len(sub), "{:d}")
        put(f"fs-filter-{name}-nsig", sum(r["p_holm"] < 0.05 for r in sub), "{:d}")
        put(f"fs-filter-{name}-absmax", max(abs(r["delta"]) for r in sub))
    put("fs-nruns", rb["summary"]["contrasts"][regimes[0]][0]["n"], "{:d}")
    put("fs-ntests-total", n_tests, "{:d}")
    # per primary contrast, over both regimes and all 14 conditions: counts and ranges of significant effects
    all_rows = [r for reg in regimes for r in primary(s["contrasts"][reg])]
    for (a, b) in CONTRAST_LABELS:
        rows = [r for r in all_rows if r["a"] == a and r["b"] == b]
        sig = [r for r in rows if r["p_holm"] < 0.05]
        put(f"fs-{a}-{b}-ntests", len(rows), "{:d}")
        put(f"fs-{a}-{b}-nsig", len(sig), "{:d}")
        put(f"fs-{a}-{b}-npos", sum(r["delta"] > 0 for r in sig), "{:d}")
        for regime in regimes:
            put(f"fs-{regime}-{a}-{b}-nsig", sum(r["p_holm"] < 0.05 for r in sig if r in primary(s["contrasts"][regime])), "{:d}")
        if sig:
            put(f"fs-{a}-{b}-sig-absmin", min(abs(r["delta"]) for r in sig))
            put(f"fs-{a}-{b}-sig-absmax", max(abs(r["delta"]) for r in sig))
            put(f"fs-{a}-{b}-sig-maxwins", max(r["a_wins"] for r in sig), "{:d}")
    rf_sig = [r for r in s["contrasts"]["mixed"] if r["a"] == "physics" and r["b"] == "rf" and r["p_holm"] < 0.05]
    put("fs-rf-nsig-mixed", len(rf_sig), "{:d}")
    if rf_sig:
        put("fs-rf-sig-min", min(-r["delta"] for r in rf_sig))
        put("fs-rf-sig-max", max(-r["delta"] for r in rf_sig))
        put("fs-rf-sig-maxwins-mixed", max(r["a_wins"] for r in rf_sig), "{:d}")

    # per-fold clean macro-F1 and per-class recall (mixed regime)
    runs = rb["runs"]
    for regime in regimes:
        for m in FS_MODELS:
            for size in (7, 14, 21):
                v = [r["test"]["clean"]["macro_f1"] for r in runs
                     if r["regime"] == regime and r["model"] == m and r["held_out_size"] == size]
                put(f"fs-{regime}-{m}-fold{size}-clean-f1", float(np.mean(v)))
            rec = np.mean([r["test"]["clean"]["recall_per_class"] for r in runs
                           if r["regime"] == regime and r["model"] == m], axis=0)
            for name, v in zip(["normal", "inner", "ball", "outer"], rec):
                put(f"fs-{regime}-{m}-recall-{name}", v)
            for c in ("white@0dB", "highpass@0dB", "lowpass@-5dB"):
                put(f"fs-{regime}-{m}-{cond_key(c)}-far",
                    float(np.mean([r["test"][c]["false_alarm_rate"] for r in runs
                                   if r["regime"] == regime and r["model"] == m])))
        # ranges quoted in the prose
        means = s["means"][regime]
        nets = [means[m]["clean"]["macro_f1"]["mean"] for m in means if m not in CLASSICAL]
        put(f"fs-{regime}-nets-clean-min", min(nets))
        put(f"fs-{regime}-nets-clean-max", max(nets))
        # fault-class F1 (healthy excluded; the healthy class leaks through the time split)
        if "fault_f1" in means["physics"]["clean"]:
            for m, v in means.items():
                put(f"fs-{regime}-{m}-clean-faultf1", v["clean"]["fault_f1"]["mean"])
            nets_ff = [means[m]["clean"]["fault_f1"]["mean"] for m in means if m not in CLASSICAL]
            put(f"fs-{regime}-nets-clean-faultf1-min", min(nets_ff))
            put(f"fs-{regime}-nets-clean-faultf1-max", max(nets_ff))
        rec = {m: np.mean([r["test"]["clean"]["recall_per_class"] for r in runs
                           if r["regime"] == regime and r["model"] == m], axis=0) for m in FS_MODELS}
        put(f"fs-{regime}-normal-recall-min", min(v[0] for v in rec.values()))
        # where unseen inner- and outer-race windows go (clean data), from the confusion matrices
        if all("confusion" in r["test"]["clean"] for r in runs):
            for m in FS_MODELS:
                conf = np.sum([r["test"]["clean"]["confusion"] for r in runs
                               if r["regime"] == regime and r["model"] == m], axis=0)
                for true, name in ((1, "inner"), (3, "outer")):
                    for pred, pname in enumerate(["normal", "inner", "ball", "outer"]):
                        put(f"fs-{regime}-{m}-{name}-as-{pname}", 100.0 * conf[true, pred] / conf[true].sum())
                put(f"fs-{regime}-{m}-iror-as-ball", 100.0 * (conf[1, 2] + conf[3, 2]) / (conf[1].sum() + conf[3].sum()))
                put(f"fs-{regime}-{m}-iror-swapped", 100.0 * (conf[1, 3] + conf[3, 1]) / (conf[1].sum() + conf[3].sum()))
                put(f"fs-{regime}-{m}-faults-as-normal", 100.0 * conf[1:, 0].sum() / conf[1:].sum())
            for key in ("iror-as-ball", "iror-swapped", "faults-as-normal"):
                shares = [float(NUM[f"fs-{regime}-{m.replace('_', '')}-{key}"]) for m in FS_MODELS]
                put(f"fs-{regime}-{key}-min", min(shares))
                put(f"fs-{regime}-{key}-max", max(shares))
        for i, name in ((1, "inner"), (2, "ball"), (3, "outer")):
            put(f"fs-{regime}-recall-{name}-min", min(v[i] for v in rec.values()))
            put(f"fs-{regime}-recall-{name}-max", max(v[i] for v in rec.values()))
    return rb


def recall_figure(rb):
    if rb is None:
        return
    runs = rb["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.9), sharey=True)
    classes = ["Normal", "Inner race", "Ball", "Outer race"]
    for ax, size in zip(axes, (7, 14, 21)):
        width = 0.13
        for i, m in enumerate(FS_MODELS):
            rec = np.mean([r["test"]["clean"]["recall_per_class"] for r in runs
                           if r["regime"] == "mixed" and r["model"] == m and r["held_out_size"] == size], axis=0)
            ax.bar(np.arange(4) + (i - 2.5) * width, rec, width, color=COLORS[m], label=SHORT[m].replace("$-$", "-"))
        ax.set_xticks(np.arange(4), classes)
        ax.set_title(f"Held-out defect size {size * 0.0254:.2f} mm")  # size is in mils (0.001 in)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].set_ylabel("Recall (%), clean test data")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(FS_MODELS), frameon=False, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    plt.savefig(os.path.join(FIG, "fig_cwru_recall.pdf"))
    plt.close()


def protocol_figure(vals_lolo, rb):
    if vals_lolo is None or rb is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharey=True)
    x_lolo = ["clean", "10dB", "5dB", "0dB", "-5dB"]
    for m in ("baseline", "physics"):
        mean = [vals_lolo(m, s).mean() for s in x_lolo]
        axes[0].plot(range(5), mean, marker="o", ms=3, color=COLORS[m], label=SHORT[m])
    axes[0].set_title("Leave-one-load-out\n(low-pass noise + drift + spikes)")
    means = rb["summary"]["means"]["lowpass"]
    x_fs = ["clean", "lowpass@10dB", "lowpass@5dB", "lowpass@0dB", "lowpass@-5dB"]
    for m in ("baseline", "physics", "wdcnn", "rf"):
        axes[1].plot(range(5), [means[m][c]["macro_f1"]["mean"] for c in x_fs], marker="o", ms=3,
                     color=COLORS[m], label=SHORT[m])
    axes[1].set_title("Fault-size hold-out\n(low-pass noise only)")
    for ax in axes:
        ax.set_xticks(range(5), ["clean", "10", "5", "0", "$-$5"])
        ax.set_xlabel("Test SNR (dB)")
        ax.set_ylim(0, 102)
        ax.grid(linestyle=":", alpha=0.6)
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[1].legend(loc="upper right", frameon=False, ncol=2)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG, "fig_cwru_protocols.pdf"))
    plt.close()


def spectra_figure():
    """Normalised power spectra of the three noise models and the residual filter's power response."""
    n, fs = 4096, config.SAMPLING_RATE_HZ
    f = np.fft.rfftfreq(n, 1 / fs)
    fig, ax = plt.subplots(figsize=(3.5, 1.8))
    for spec, color in (("lowpass", "#2563eb"), ("white", "#64748b"), ("highpass", "#dc2626")):
        H = np.abs(np.fft.rfft(noise_kernel(spec), n)) ** 2
        ax.plot(f / 1000, 10 * np.log10(H / H.max() + 1e-12), color=color, label=f"{spec} noise PSD")
        share = H[f < 1000].sum() / H.sum() * 100
        put(f"noise-{spec}-below1k", share, "{:.0f}")
    ma = np.ones(11) / 11
    Hr = np.abs(1 - np.fft.rfft(ma, n) * np.exp(-1j * 2 * np.pi * f / fs * -5)) ** 2
    ax.plot(f / 1000, 10 * np.log10(Hr / Hr.max() + 1e-12), "k--", label="residual filter $|H_r|^2$")
    put("filter-halfamp-hz", float(f[np.argmax(np.sqrt(Hr) > 0.5)]), "{:.0f}")
    put("filter-maxgain", float(np.sqrt(Hr.max())), "{:.2f}")  # side-lobe peak of |H_r| (>1: amplification)
    put("filter-maxgain-hz", float(f[np.argmax(Hr)]), "{:.0f}")
    put("filter-halfamp-hz-pu", float(f[np.argmax(np.sqrt(Hr) > 0.5)]) * 16000 / fs, "{:.0f}")
    ax.set_xlim(0, fs / 2000)
    ax.set_ylim(-40, 3)
    ax.set_xlabel("Frequency (kHz) at 12 kHz sampling")
    ax.set_ylabel("Normalised power (dB)")
    ax.grid(linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=False)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG, "fig_noise_spectra.pdf"))
    plt.close()


# ---------------------------------------------------------------------------
# Paderborn study
# ---------------------------------------------------------------------------
PU_CONDS = ["clean", "lowpass@0dB", "lowpass@-5dB", "white@0dB", "white@-5dB", "highpass@0dB", "highpass@-5dB"]


def paderborn():
    out = {}
    for protocol in ("real_cv", "a2r"):
        res = load(os.path.join("results", f"paderborn_{protocol}_metrics.json"))
        prefix = f"pu-{protocol.replace('_', '')}"
        if res is None or "summary" not in res:
            ncol = len(PU_CONDS) + 1
            write(f"tab_pu_{protocol}.tex", f"\\multicolumn{{{ncol}}}{{c}}{{{TBD}: experiment running}} \\\\\n")
            write(f"tab_pu_{protocol}_contrasts.tex", f"\\multicolumn{{{ncol}}}{{c}}{{{TBD}: experiment running}} \\\\\n")
            put(f"{prefix}-status", "pending")
            # same keys as the complete case, explicitly marked TBD
            for regime in ("lowpass", "mixed"):
                for m in FS_MODELS:
                    put(f"{prefix}-{regime}-{m}-measacc", TBD)
                    for c in PU_CONDS:
                        put(f"{prefix}-{regime}-{m}-{cond_key(c)}-f1", TBD)
            for (a, b) in CONTRAST_LABELS:
                put(f"{prefix}-{a}-{b}-nsig", TBD)
                put(f"{prefix}-{a}-{b}-ntests", TBD)
            for k in ("nruns", "filter-ntests", "filter-nsig", "ntests-per-regime"):
                put(f"{prefix}-{k}", TBD)
            continue
        regimes = list(res["header"]["regimes"])
        means, contrasts = res["summary"]["means"], res["summary"]["contrasts"]
        models = [m for m in FS_MODELS if m in means[regimes[0]]]
        write(f"tab_pu_{protocol}.tex", results_table(means, regimes, models, PU_CONDS, prefix))
        write(f"tab_pu_{protocol}_contrasts.tex", contrast_table(contrasts, regimes, PU_CONDS, prefix))
        SECONDARY_TABLE["P4" if protocol == "real_cv" else "P3"] = secondary_rows(
            means, contrasts, regimes, PU_CONDS + ["drift+spikes"], prefix,
            "P4: real-damage bearing cross-validation" if protocol == "real_cv" else "P3: artificial $\\rightarrow$ real damage")
        strong_noise_numbers(means, contrasts, regimes, PU_CONDS, prefix)
        for regime in regimes:
            for m in means[regime]:
                put(f"{prefix}-{regime}-{m}-measacc", means[regime][m]["clean"]["measurement_accuracy"]["mean"])
                rec = np.mean([r["test"]["clean"]["recall_per_class"] for r in res["runs"]
                               if r["regime"] == regime and r["model"] == m], axis=0)
                for name, v in zip(["healthy", "inner", "outer"], rec):
                    put(f"{prefix}-{regime}-{m}-recall-{name}", v)
                for c in ("white@0dB", "highpass@0dB", "lowpass@-5dB"):
                    for metric, short in (("false_alarm_rate", "far"), ("missed_fault_rate", "miss")):
                        put(f"{prefix}-{regime}-{m}-{cond_key(c)}-{short}",
                            float(np.mean([r["test"][c][metric] for r in res["runs"]
                                           if r["regime"] == regime and r["model"] == m])))
        nets = [means[reg][m]["clean"]["macro_f1"]["mean"] for reg in regimes for m in means[reg] if m not in CLASSICAL]
        put(f"{prefix}-nets-clean-min", min(nets))
        put(f"{prefix}-nets-clean-max", max(nets))
        all_rows = [r for reg in regimes for r in contrasts[reg]]
        for (a, b) in CONTRAST_LABELS:
            rows = [r for r in all_rows if r["a"] == a and r["b"] == b]
            sig = [abs(r["delta"]) for r in rows if r["p_holm"] < 0.05]
            put(f"{prefix}-{a}-{b}-nsig", len(sig), "{:d}")
            put(f"{prefix}-{a}-{b}-ntests", len(rows), "{:d}")
            if sig:
                put(f"{prefix}-{a}-{b}-sig-absmin", min(sig))
                put(f"{prefix}-{a}-{b}-sig-absmax", max(sig))
        filt = [r for r in all_rows if (r["a"], r["b"]) in (("baseline_hp", "baseline"), ("physics", "no_residual"))]
        put(f"{prefix}-filter-ntests", len(filt), "{:d}")
        put(f"{prefix}-filter-nsig", sum(r["p_holm"] < 0.05 for r in filt), "{:d}")
        put(f"{prefix}-ntests-per-regime", len(primary(contrasts[regimes[0]])), "{:d}")
        put(f"{prefix}-nruns", contrasts[regimes[0]][0]["n"], "{:d}")
        put(f"{prefix}-status", "complete")
        out[protocol] = (res, regimes, models)
    return out


def measacc_table(pu, sanity):
    """Measurement-level accuracy on clean test data (both regimes, both protocols) plus reference levels."""
    cols = [(p, reg) for p in ("real_cv", "a2r") for reg in ("lowpass", "mixed")]
    if any(p not in pu for p, _ in cols):
        write("tab_pu_measacc.tex", f"\\multicolumn{{5}}{{c}}{{{TBD}: experiment running}} \\\\\n")
        return
    rows = []
    extra = ["kin"] if all("kin" in pu[p][0]["summary"]["means"][reg] for p, reg in cols) else []
    for m in FS_MODELS + extra:
        cells = []
        for p, reg in cols:
            e = pu[p][0]["summary"]["means"][reg][m]["clean"]["measurement_accuracy"]
            cells.append(pm(e["mean"], e["std"]))
        rows.append(f"{SHORT[m]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
    if sanity:
        maj = [f"{sanity['chance'][p]['majority_measurement_accuracy']:.1f}" for p, _ in cols]
        rows.append("Majority class & " + " & ".join(maj) + " \\\\")
    write("tab_pu_measacc.tex", "\n".join(rows) + "\n")


def paderborn_sanity():
    s = load(os.path.join("results", "paderborn_sanity.json"))
    for p in ("real_cv", "a2r"):
        c = (s or {}).get("chance", {}).get(p)
        put(f"pu-chance-{p.replace('_', '')}-f1", c["random_macro_f1"] if c else TBD)
        put(f"pu-chance-{p.replace('_', '')}-majority", c["majority_measurement_accuracy"] if c else TBD)
    # how far the best network lies above random guessing on clean data, over both protocols
    above = [float(NUM[f"pu-{p}-nets-clean-max"]) - float(NUM[f"pu-chance-{p}-f1"]) for p in ("realcv", "a2r")
             if NUM.get(f"pu-{p}-nets-clean-max", TBD) != TBD and NUM.get(f"pu-chance-{p}-f1", TBD) != TBD]
    put("pu-nets-above-chance-max", max(above) if above else TBD, "{:.0f}")
    for key in ("leaky", "disjoint"):
        for stat in ("macro_f1_mean", "macro_f1_min", "macro_f1_max", "measurement_accuracy_mean",
                     "measurement_accuracy_min", "measurement_accuracy_max"):
            name = f"pu-sanity-{key}-{stat.replace('_', '')}"
            put(name, s[f"{key}_summary"][stat] if s else TBD)
    if s:
        cases = dominant = dominant_wrong = 0
        for fold in s["disjoint"]:
            for b, rec in fold["per_bearing"].items():
                counts = rec["predicted_counts"]
                share = 100.0 * max(counts) / sum(counts)
                put(f"pu-sanity-{fold['fold'].replace(' ', '')}-{b}-pred",
                    ["healthy", "inner ring", "outer ring"][int(np.argmax(counts))])
                put(f"pu-sanity-{fold['fold'].replace(' ', '')}-{b}-share", share)
                cases += 1
                if share >= 90:
                    dominant += 1
                    dominant_wrong += int(np.argmax(counts)) != rec["true"]
        # test-bearing cases in which >= 90% of the windows receive one label, and how many of those are wrong
        put("pu-sanity-cases", cases, "{:d}")
        put("pu-sanity-dominant", dominant, "{:d}")
        put("pu-sanity-dominant-wrong", dominant_wrong, "{:d}")
    else:
        for k in ("cases", "dominant", "dominant-wrong"):
            put(f"pu-sanity-{k}", TBD)


def paderborn_figure(pu):
    path = os.path.join(FIG, "fig_paderborn.pdf")
    if "real_cv" not in pu:
        fig, ax = plt.subplots(figsize=(7.1, 1.6))
        ax.text(0.5, 0.5, "PLACEHOLDER - Paderborn experiment not finished.\nThis panel is regenerated from "
                "results/paderborn_real_cv_metrics.json by make_paper_assets.py.", ha="center", va="center")
        ax.set_axis_off()
        plt.savefig(path)
        plt.close()
        return
    res, regimes, models = pu["real_cv"]
    regime = "mixed" if "mixed" in regimes else regimes[0]
    means = res["summary"]["means"][regime]
    models = models + [m for m in ("kin",) if m in means]
    sanity = load(os.path.join("results", "paderborn_sanity.json"))
    chance = sanity["chance"]["real_cv"]["random_macro_f1"] if sanity and "chance" in sanity else None
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.9), sharey=True)
    for ax, spec in zip(axes, ("lowpass", "white", "highpass")):
        cs = ["clean"] + [f"{spec}@{s}dB" for s in ("10", "5", "0", "-5")]
        for m in models:
            ax.plot(range(5), [means[m][c]["macro_f1"]["mean"] for c in cs], marker="o", ms=3, color=COLORS[m],
                    label=SHORT[m], linewidth=1.8 if m == "physics" else 1.0)
        if chance is not None:
            ax.axhline(chance, color="k", linestyle=":", linewidth=1.0, label="random guessing")
        ax.set_xticks(range(5), ["clean", "10", "5", "0", "$-$5"])
        ax.set_title(f"Test noise: {spec}")
        ax.set_xlabel("Test SNR (dB)")
        ax.set_ylim(0, 60)
        ax.grid(linestyle=":", alpha=0.6)
    axes[0].set_ylabel("Macro-F1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
    plt.savefig(path)
    plt.close()


# ---------------------------------------------------------------------------
# Dataset facts (computed from the processed arrays where available)
# ---------------------------------------------------------------------------
def shortcut_numbers():
    """CWRU preprocessing-artefact check (cwru_shortcut_check.py): separability of healthy vs faulty
    windows, max over the four loads, without and with the common band limit."""
    sc = load(os.path.join("results", "cwru_shortcut_check.json"))
    if sc is None:
        return
    put("cwru-bandlimit-hz", sc["band_limit_hz"], "{:d}")
    for variant, tag in (("without_band_limit", "before"), ("with_band_limit", "after")):
        loads = sc[variant].values()
        for key in ("edge_clean", "distinct_values", "edge_lowpass_15dB", "edge_white_15dB"):
            put(f"shortcut-{tag}-{key.replace('_', '')}", max(v[key] for v in loads), "{:.2f}")
        put(f"shortcut-{tag}-edgedb-healthy", float(np.median([v["edge_clean_healthy_db"] for v in loads])), "{:.0f}")
        put(f"shortcut-{tag}-edgedb-faulty", float(np.median([v["edge_clean_faulty_db"] for v in loads])), "{:.0f}")
        if "line_band_hz" not in sc:
            continue
        # Interference line near 4.2 kHz (Smith and Randall 2015): separability, worst load and
        # noise condition; median share of window power per load (%); absolute level healthy - faulty
        put(f"shortcut-{tag}-line-sep-min",
            min(min(v["line_clean"], v["line_lowpass_15dB"], v["line_white_15dB"]) for v in loads), "{:.2f}")
        put(f"shortcut-{tag}-line-cleansep-min", min(v["line_clean"] for v in loads), "{:.2f}")
        if tag == "before" and "transition_share_pct" in next(iter(loads)):
            # share of window power in 3.6-4.0 kHz before band limiting, median over loads, per class
            shares = np.median([v["transition_share_pct"] for v in loads], axis=0)
            for name, value in zip(("normal", "inner", "ball", "outer"), shares):
                put(f"shortcut-transition-{name}-pct", float(value))
            peaks = np.array([v["peak_above_2khz_hz"] for v in loads])  # (loads, classes)
            put("shortcut-faultpeak-hz-min", float(peaks[:, 1:].min()), "{:.0f}")
            put("shortcut-faultpeak-hz-max", float(peaks[:, 1:].max()), "{:.0f}")
        put(f"shortcut-{tag}-line-noisysep-max",
            max(max(v["line_lowpass_15dB"], v["line_white_15dB"]) for v in loads), "{:.2f}")
        for cls in ("healthy", "faulty"):
            levels = [v[f"line_clean_{cls}_db"] for v in loads]
            put(f"shortcut-{tag}-line-{cls}-db-min", min(levels), "{:.0f}")
            put(f"shortcut-{tag}-line-{cls}-db-max", max(levels), "{:.0f}")
        for cls in ("healthy", "faulty"):
            shares = [100 * 10 ** (v[f"line_clean_{cls}_db"] / 10) for v in loads]
            put(f"shortcut-{tag}-line-{cls}-pct-min", min(shares), "{:.2f}" if cls == "faulty" else "{:.1f}")
            put(f"shortcut-{tag}-line-{cls}-pct-max", max(shares), "{:.2f}" if cls == "faulty" else "{:.1f}")
        put(f"shortcut-{tag}-line-absdb-min", min(v["line_abs_healthy_vs_faulty_db"] for v in loads), "{:.0f}")
        put(f"shortcut-{tag}-line-absdb-max", max(v["line_abs_healthy_vs_faulty_db"] for v in loads), "{:.0f}")


# ---------------------------------------------------------------------------
# Sensitivity to the CWRU band limit (CWRU_VARIANT=sharp: elliptic low-pass, flat to 3.9 kHz)
# ---------------------------------------------------------------------------
def band_limit_headline(bench, rob):
    """The CWRU quantities the paper's conclusions rest on, from one set of P1 and P2 results.
    Each entry: (text for the table cell, significant after Holm, value for the keys)."""
    vals = lolo_vals(bench["runs"])
    tests = {(m, s): (d, wins, n, pa) for m, s, d, wins, n, p, pa in lolo_tests(vals)}
    out = {}
    for key, model, snr, flip in (("p1-pac-cnn-5dB", "baseline", "5dB", False),
                                  ("p1-pac-cnn-0dB", "baseline", "0dB", False),
                                  ("p1-pac-pachp-0dB", "no_residual", "0dB", False),
                                  ("p1-dual-pac-0dB", "no_dual", "0dB", True),
                                  ("p1-dual-pac--5dB", "no_dual", "-5dB", True)):
        d, wins, n, pa = tests[(model, snr)]
        diff = vals(model, snr) - vals("physics", snr) if flip else vals("physics", snr) - vals(model, snr)
        out[key] = (f"{sgn(float(diff.mean()))} ({int((diff > 0).sum())}/{n})", pa < 0.05, float(diff.mean()))
    out["p1-nsig"] = (f"{sum(t[3] < 0.05 for t in tests.values())} of {len(tests)}", False,
                      sum(t[3] < 0.05 for t in tests.values()))

    s = rob["summary"]
    regimes = list(rob["protocol"]["regimes"])
    rows = [r for reg in regimes for r in s["contrasts"][reg]]
    pair = lambda a, b: [r for r in rows if r["a"] == a and r["b"] == b]
    filt = pair("baseline_hp", "baseline") + pair("physics", "no_residual")
    out["p2-filter-nsig"] = (f"{sum(r['p_holm'] < 0.05 for r in filt)} of {len(filt)}", False,
                             sum(r["p_holm"] < 0.05 for r in filt))
    for cond in ("lowpass@0dB", "white@0dB", "highpass@0dB"):
        cells, sig_any = [], False
        for reg in regimes:
            r = next(r for r in s["contrasts"][reg]
                     if r["a"] == "baseline_hp" and r["b"] == "baseline" and r["condition"] == cond)
            cells.append(f"\\textbf{{{sgn(r['delta'])}}}" if r["p_holm"] < 0.05 else sgn(r["delta"]))
            sig_any |= r["p_holm"] < 0.05
        out[f"p2-hp-cnn-{cond_key(cond)}"] = (", ".join(cells), False, sig_any)
    for key, a, b, better in (("p2-pac-cnn", "physics", "baseline", None),
                              ("p2-wdcnn-pac", "physics", "wdcnn", -1),
                              ("p2-rf-pac", "physics", "rf", -1)):
        sub = pair(a, b)
        n_sig = sum(r["p_holm"] < 0.05 and (better is None or np.sign(r["delta"]) == better) for r in sub)
        out[key] = (f"{n_sig} of {len(sub)}", False, n_sig)
    sub = pair("no_dual", "physics")
    better = sum(r["p_holm"] < 0.05 and r["delta"] > 0 for r in sub)
    worse = sum(r["p_holm"] < 0.05 and r["delta"] < 0 for r in sub)
    out["p2-dual-pac"] = (f"{better} / {worse}", False, (better, worse))
    means = s["means"]["mixed"]
    nets = [m for m in means if m not in CLASSICAL + ADDED]  # the same ten models in both variants
    for key, metric in (("p2-nets-f1", "macro_f1"), ("p2-nets-faultf1", "fault_f1")):
        v = [means[m]["clean"][metric]["mean"] for m in nets]
        out[key] = (f"{min(v):.1f}--{max(v):.1f}", False, (min(v), max(v)))
    return out


SENSITIVITY_ROWS = [
    ("p1-pac-cnn-5dB", "P1, 5\\,dB: PAC $-$ CNN"),
    ("p1-pac-cnn-0dB", "P1, 0\\,dB: PAC $-$ CNN"),
    ("p1-pac-pachp-0dB", "P1, 0\\,dB: PAC $-$ PAC$-$HP"),
    ("p1-dual-pac-0dB", "P1, 0\\,dB: PAC$-$dual $-$ PAC"),
    ("p1-dual-pac--5dB", "P1, $-5$\\,dB: PAC$-$dual $-$ PAC"),
    ("p1-nsig", "P1: significant contrasts"),
    ("p2-filter-nsig", "P2: sig.\\ front-end contrasts"),
    ("p2-hp-cnn-lowpass0dB", "P2, LP\\,0: CNN+HP $-$ CNN"),
    ("p2-hp-cnn-white0dB", "P2, W\\,0: CNN+HP $-$ CNN"),
    ("p2-hp-cnn-highpass0dB", "P2, HP\\,0: CNN+HP $-$ CNN"),
    ("p2-pac-cnn", "P2: PAC vs CNN significant"),
    ("p2-wdcnn-pac", "P2: WDCNN-s sig.\\ better"),
    ("p2-rf-pac", "P2: Env-RF sig.\\ better"),
    ("p2-dual-pac", "P2: PAC$-$dual sig.\\ better/worse"),
    ("p2-nets-f1", "P2: networks, clean macro-F1"),
    ("p2-nets-faultf1", "P2: networks, clean fault-F1"),
]


def sensitivity():
    """Table and keys comparing the main CWRU results (3.6 kHz band limit) with the sharp-filter
    variant (results/sensitivity_sharp, from CWRU_VARIANT=sharp)."""
    sens = os.path.join("results", "sensitivity_sharp")
    pairs = {"main": (load(os.path.join("results", "benchmark_metrics.json")),
                      load(os.path.join("results", "robustness_metrics.json"))),
             "sharp": (load(os.path.join(sens, "benchmark_metrics.json")),
                       load(os.path.join(sens, "robustness_metrics.json")))}
    sc = load(os.path.join(sens, "cwru_shortcut_check.json"))
    if sc is not None:
        loads = sc["with_band_limit"].values()
        put("sens-sharp-pass-hz", config.SHARP_PASS_HZ, "{:d}")
        put("sens-sharp-stop-hz", config.SHARP_STOP_HZ, "{:d}")
        put("sens-sharp-line-cleansep-max", max(v["line_clean"] for v in loads), "{:.2f}")
        put("sens-sharp-line-noisysep-max",
            max(max(v["line_lowpass_15dB"], v["line_white_15dB"]) for v in loads), "{:.2f}")
        put("sens-sharp-artefact-sep-max", max(max(v["edge_clean"], v["distinct_values"]) for v in loads), "{:.2f}")
        shares = np.median([v["transition_share_pct"] for v in loads], axis=0)
        for name, value in zip(("normal", "inner", "ball", "outer"), shares):
            put(f"sens-sharp-transition-{name}-pct", float(value))
    if any(x is None for pair in pairs.values() for x in pair) or any("summary" not in rob for _, rob in pairs.values()):
        return  # a run is missing or still in progress (its results have no summary yet)
    heads = {k: band_limit_headline(*v) for k, v in pairs.items()}
    rows = []
    for key, label in SENSITIVITY_ROWS:
        cells = []
        for variant in ("main", "sharp"):
            text, sig, value = heads[variant][key]
            cells.append(f"\\textbf{{{text}}}" if sig else text)
            put(f"sens-{variant}-{key}", text.replace("\\textbf", ""))
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    write("tab_sensitivity.tex", "\n".join(rows) + "\n")


def fold_numbers():
    """Fold-level view (fold_level_stats.py): for the contrasts that are significant at run level, how
    many folds agree in sign; for P4, how many contrasts the corrected resampled t-test confirms."""
    fs = load(os.path.join("results", "fold_level_stats.json"))
    if fs is None:
        return
    significant = lambda p: p.startswith("<") or float(p) < 0.05
    if "p1_lolo" in fs:
        rows = [r for r in fs["p1_lolo"]
                if significant(NUM.get(f"lolo-{r['b'].replace('_', '')}-{r['condition']}-pholm", "1"))]
        put("foldstats-p1-runsig", len(rows), "{:d}")
        put("foldstats-p1-runsig-allfolds", sum(r["folds_agree"] == r["n_folds"] for r in rows), "{:d}")
    for key, results_file, tag in (("p2_fault_size", "robustness_metrics.json", "p2"),
                                   ("p4_real_cv", "paderborn_real_cv_metrics.json", "p4")):
        res = load(os.path.join("results", results_file))
        if key not in fs or res is None:
            continue
        sig = {(reg, r["a"], r["b"], r["condition"]) for reg, rows in res["summary"]["contrasts"].items()
               for r in rows if r["p_holm"] < 0.05}
        fold_rows = [(reg, r) for reg, rows in fs[key].items() for r in rows]
        runsig = [r for reg, r in fold_rows if (reg, r["a"], r["b"], r["condition"]) in sig]
        put(f"foldstats-{tag}-ntests", len(fold_rows), "{:d}")
        put(f"foldstats-{tag}-runsig", len(runsig), "{:d}")
        put(f"foldstats-{tag}-runsig-allfolds", sum(r["folds_agree"] == r["n_folds"] for r in runsig), "{:d}")
        put(f"foldstats-{tag}-runsig-minagree", min((r["folds_agree"] for r in runsig), default=0), "{:d}")
        put(f"foldstats-{tag}-nfolds", fold_rows[0][1]["n_folds"], "{:d}")
        if tag == "p4":
            put("foldstats-p4-nbsig", sum(r["p_nb_holm"] < 0.05 for _, r in fold_rows), "{:d}")
            put("foldstats-p4-nb-minp", min(r["p_nb"] for _, r in fold_rows), "{:.3f}")


def curve_numbers():
    """Convergence check (training_curves.py): training loss at epoch 15 and how test macro-F1 at the
    last epoch and at its best epoch compare with epoch 15 (one fold per data set, seed 0)."""
    tc = load(os.path.join("results", "training_curves.json"))
    if tc is None:
        return
    logs = [log for key in ("cwru_p2_fold14", "pu_p4_fold1") for log in tc[key].values()]
    put("curves-epochs", tc["epochs"], "{:d}")
    put("curves-loss15-max", max(log["loss"][14] for log in logs), "{:.3f}")
    d_last = [log["test_macro_f1"][-1] - log["test_macro_f1"][14] for log in logs]
    d_best = [max(log["test_macro_f1"]) - log["test_macro_f1"][14] for log in logs]
    put("curves-dlast-min", min(d_last))
    put("curves-dlast-max", max(d_last))
    put("curves-nlast-lower", sum(d < 0 for d in d_last), "{:d}")
    put("curves-nruns", len(logs), "{:d}")
    put("curves-dbest-max", max(d_best))


def dataset_numbers():
    total = 0
    for load in config.ALL_LOADS:
        p = os.path.join(config.PROCESSED_DIR, f"load{load}.npz")
        if os.path.exists(p):
            total += len(np.load(p)["y"])
    put("cwru-windows", f"{total:,}".replace(",", "{,}") if total else TBD)
    from download_data import FILES
    put("cwru-recordings", len(FILES), "{:d}")
    from download_paderborn import BEARINGS
    put("pu-bearings", len(BEARINGS), "{:d}")


# ---------------------------------------------------------------------------
# Lab workstation runs (paper/review/ANALYSIS_PLAN_2026-10-28.md): AdaBN on every batch-norm network
# (family adabn) in P2 and at all four Paderborn operating settings, and a reproducibility check of the
# runs that repeat published experiments on the lab machine.
LAB = os.path.join("results", "lab")
PU_SETTINGS = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
LAB_SOURCES = [("fs", "P2", os.path.join(LAB, "cwru", "robustness_metrics.json"))] + [
    (f"{p.replace('_', '')}-{s}", f"{'P4' if p == 'real_cv' else 'P3'}, {s.replace('_', r'\_')}",
     os.path.join(LAB, f"pu_{s}", f"paderborn_{p}_metrics.json"))
    for p in ("real_cv", "a2r") for s in PU_SETTINGS]


def lab_adabn():
    """Table and keys of the adabn family (A1-A4: each batch-norm network with and without AdaBN)."""
    rows, agg = [], {}
    for key, label, path in LAB_SOURCES:
        res = load(path)
        if res is None:
            continue
        regimes = list((res.get("protocol") or res["header"])["regimes"])
        fam = [r for reg in regimes for r in res["summary"]["contrasts"][reg] if r["family"] == "adabn"]
        put(f"lab-adabn-ntests-per-regime", len(fam) // len(regimes), "{:d}")
        cells = []
        for name, pick in (("m5", lambda c: c.endswith("@-5dB")), ("z", lambda c: c.endswith("@0dB")),
                           ("clean", lambda c: c == "clean")):
            sel = [r for r in fam if pick(r["condition"])]
            better = [r["delta"] for r in sel if r["p_holm"] < 0.05 and r["delta"] > 0]
            worse = [r["delta"] for r in sel if r["p_holm"] < 0.05 and r["delta"] < 0]
            proto = key.split("-")[0]
            a = agg.setdefault((proto, name), {"n": 0, "better": [], "worse": [], "rows_worse": 0, "rows_better": 0})
            a["n"] += len(sel); a["better"] += better; a["worse"] += worse
            a["rows_worse"] += bool(worse); a["rows_better"] += bool(better)
            cell = f"{len(better)}/{len(sel)}"
            if better:
                cell += f" ({min(better):.1f}--{max(better):.1f})"
            if worse:
                cell += f", worse {len(worse)} ({sgn(min(worse))} to {sgn(max(worse))})" if len(worse) > 1 else f", worse 1 ({sgn(worse[0])})"
            cells.append(cell)
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    if not rows:
        return
    write("tab_lab_adabn.tex", "\n".join(rows) + "\n")
    put("lab-nsettings", len(PU_SETTINGS), "{:d}")
    for (proto, name), a in agg.items():
        p = f"lab-adabn-{proto}-{name}"
        put(f"{p}-ntests", a["n"], "{:d}")
        put(f"{p}-nbetter", len(a["better"]), "{:d}")
        put(f"{p}-nworse", len(a["worse"]), "{:d}")
        put(f"{p}-nsettings-worse", a["rows_worse"], "{:d}")
        put(f"{p}-nsettings-better", a["rows_better"], "{:d}")
        if a["better"]:
            put(f"{p}-gain-min", min(a["better"])); put(f"{p}-gain-max", max(a["better"]))
        if a["worse"]:
            put(f"{p}-loss-min", -max(a["worse"])); put(f"{p}-loss-max", -min(a["worse"]))


def lab_folds():
    """Fold-level view of the AdaBN gains at -5 dB (fold_level_stats.py run on each lab folder)."""
    p2 = load(os.path.join(LAB, "cwru", "fold_level_stats.json"))
    p4 = [load(os.path.join(LAB, f"pu_{s}", "fold_level_stats.json")) for s in PU_SETTINGS]
    if p2 is None or any(f is None for f in p4):
        return
    m5 = lambda rows: [r for r in rows if r["family"] == "adabn" and r["condition"].endswith("@-5dB")]
    rows2 = m5([r for reg in p2["p2_fault_size"].values() for r in reg])
    put("lab-fold-p2-m5-n", len(rows2), "{:d}")
    put("lab-fold-p2-m5-allagree", sum(r["folds_agree"] == r["n_folds"] for r in rows2), "{:d}")
    rows4 = m5([r for f in p4 for reg in f["p4_real_cv"].values() for r in reg])
    put("lab-fold-p4-m5-n", len(rows4), "{:d}")
    put("lab-fold-p4-m5-allagree", sum(r["folds_agree"] == r["n_folds"] for r in rows4), "{:d}")
    put("lab-fold-p4-m5-nbsig", sum(r["p_nb_holm"] < 0.05 for r in rows4), "{:d}")
    put("lab-fold-p4-m5-minp", min(r["p_nb"] for r in rows4), "{:.3f}")


def lab_settings():
    """Paderborn at the four operating settings: clean scores, primary contrasts, and primary contrasts that
    are significant in the opposite direction to the published N15_M07_F10 results (the analysis plan's test
    of whether a conclusion changes)."""
    SHORT.update({f"{b}_adabn": f"{SHORT[b]}+AdaBN" for b in ("baseline", "baseline_hp", "no_residual", "physics")})
    rows, above, opp_all, forest_top, filt_sig = [], [], [], 0, 0
    for p in ("real_cv", "a2r"):
        pk = p.replace("_", "")
        chance = float(NUM.get(f"pu-chance-{pk}-f1", "nan"))
        pub = load(os.path.join("results", f"paderborn_{p}_metrics.json"))
        ref = {(r["a"], r["b"], r["condition"], reg): r for reg in pub["summary"]["contrasts"]
               for r in pub["summary"]["contrasts"][reg] if r.get("family", "primary") == "primary" and r["p_holm"] < 0.05}
        for s in PU_SETTINGS:
            res = load(os.path.join(LAB, f"pu_{s}", f"paderborn_{p}_metrics.json"))
            if res is None:
                return
            means, con = res["summary"]["means"], res["summary"]["contrasts"]
            best = {m: max(means[reg][m]["clean"]["macro_f1"]["mean"] for reg in means) for m in means["mixed"]}
            nets = {m: v for m, v in best.items() if m not in CLASSICAL}
            top_net = max(nets, key=nets.get)
            top_forest = max(CLASSICAL, key=best.get)
            forest_top += best[top_forest] > nets[top_net]
            above.append(nets[top_net] - chance)
            prim = [(r, reg) for reg in con for r in con[reg] if r["family"] == "primary"]
            sig = [(r, reg) for r, reg in prim if r["p_holm"] < 0.05]
            opp = [(r, reg) for r, reg in sig if (k := (r["a"], r["b"], r["condition"], reg)) in ref
                   and np.sign(ref[k]["delta"]) != np.sign(r["delta"])]
            opp_all += [(p, s, r, reg) for r, reg in opp]
            nf = sum((r["a"], r["b"]) in (("baseline_hp", "baseline"), ("physics", "no_residual")) for r, _ in sig)
            filt_sig += nf
            label = f"{'P4' if p == 'real_cv' else 'P3'}, {s.replace('_', r'\_')}"
            rows.append(f"{label} & {min(nets.values()):.1f}--{nets[top_net]:.1f} ({SHORT[top_net]}) & "
                        f"{best[top_forest]:.1f} ({SHORT[top_forest]}) & {len(sig)}/{len(prim)} & {nf} & {len(opp)} \\\\")
            if s != PU_SETTINGS[0]:
                put(f"lab-{pk}-{s}-nets-max", nets[top_net]); put(f"lab-{pk}-{s}-topnet", SHORT[top_net])
    write("tab_lab_settings.tex", "\n".join(rows) + "\n")
    put("lab-above-chance-max", max(above), "{:.0f}")
    put("lab-forest-top", forest_top, "{:d}"); put("lab-nrows", len(rows), "{:d}")
    put("lab-filter-nsig", filt_sig, "{:d}")
    put("lab-opp-n", len(opp_all), "{:d}")
    if opp_all:
        pairs = sorted({(r["a"], r["b"], p, s) for p, s, r, _ in opp_all})
        put("lab-opp-what", "; ".join(f"{SHORT[a]} $-$ {SHORT[b]} in {'P4' if p == 'real_cv' else 'P3'} at "
                                       f"{s.replace('_', r'\_')}" for a, b, p, s in pairs))
        conds = sorted({tuple(r["condition"].split("@")) for _, _, r, _ in opp_all}, key=lambda c: (c[0], -float(c[1][:-2])))
        put("lab-opp-conds", ", ".join(f"{spec} noise at ${snr[:-2]}$\\,dB" for spec, snr in conds))
        d = [abs(r["delta"]) for *_, r, _ in opp_all]
        put("lab-opp-min", min(d)); put("lab-opp-max", max(d))


def lab_reproducibility():
    """The lab re-runs of P2, P3 and P4 at N15_M07_F10 against the published (laptop) results."""
    pairs = [("fs", "robustness_metrics.json", os.path.join(LAB, "cwru", "robustness_metrics.json"))] + [
        (p.replace("_", ""), f"paderborn_{p}_metrics.json", os.path.join(LAB, "pu_N15_M07_F10", f"paderborn_{p}_metrics.json"))
        for p in ("real_cv", "a2r")]
    tot = {"both": 0, "laptop": 0, "lab": 0, "flips": 0, "n": 0}
    for key, pub_name, lab_path in pairs:
        pub, lab = load(os.path.join("results", pub_name)), load(lab_path)
        if pub is None or lab is None:
            return
        regimes = list(pub["summary"]["means"])
        nets, forests = [], []
        for reg in regimes:
            mp, ml = pub["summary"]["means"][reg], lab["summary"]["means"][reg]
            for m in mp:
                if m not in ml:
                    continue
                d = [abs(ml[m][c]["macro_f1"]["mean"] - mp[m][c]["macro_f1"]["mean"]) for c in mp[m]]
                (forests if m in CLASSICAL else nets).extend(d)
            cp = {(r["a"], r["b"], r["condition"]): r for r in pub["summary"]["contrasts"][reg]}
            cl = {(r["a"], r["b"], r["condition"]): r for r in lab["summary"]["contrasts"][reg]}
            for k in cp.keys() & cl.keys():
                sp, sl = cp[k]["p_holm"] < 0.05, cl[k]["p_holm"] < 0.05
                tot["n"] += 1
                tot["both"] += sp and sl
                tot["laptop"] += sp and not sl
                tot["lab"] += sl and not sp
                tot["flips"] += sp and sl and np.sign(cp[k]["delta"]) != np.sign(cl[k]["delta"])
        put(f"repro-{key}-nets-mad", float(np.mean(nets)))
        put(f"repro-{key}-nets-max", float(np.max(nets)))
        put(f"repro-{key}-forests-mad", float(np.mean(forests)))
    for k, v in tot.items():
        put(f"repro-sig-{k}", v, "{:d}")
    mads = [float(NUM[f"repro-{k}-nets-mad"]) for k, _, _ in pairs]
    put("repro-nets-mad-min", min(mads)); put("repro-nets-mad-max", max(mads))
    put("repro-nets-max", max(float(NUM[f"repro-{k}-nets-max"]) for k, _, _ in pairs))
    # Kin-RF on P3: shift per seed, and the scikit-learn version check behind it
    pub, lab = load(os.path.join("results", "paderborn_a2r_metrics.json")), load(pairs[2][2])
    shift = []
    for reg in pub["header"]["regimes"]:
        a = {r["seed"]: r["test"]["clean"]["macro_f1"] for r in pub["runs"] if r["model"] == "kin" and r["regime"] == reg}
        b = {r["seed"]: r["test"]["clean"]["macro_f1"] for r in lab["runs"] if r["model"] == "kin" and r["regime"] == reg}
        shift += [b[s] - a[s] for s in a]
    put("repro-a2r-kin-shift-min", min(shift)); put("repro-a2r-kin-shift-max", max(shift))
    put("repro-a2r-kin-nhigher", sum(s > 0 for s in shift), "{:d}"); put("repro-a2r-kin-nruns", len(shift), "{:d}")
    check = load(os.path.join(LAB, "sklearn_version_check.json"))
    if check and len(check) >= 2:
        old, new = check[0], check[-1]
        put("sk-old", old["sklearn"]); put("sk-new", new["sklearn"])
        for side, rec in (("old", old), ("new", new)):
            put(f"sk-{side}-kin", rec["kin_macro_f1"]); put(f"sk-{side}-rf", rec["rf_macro_f1"])
        put("sk-lab-kin", next(r["test"]["clean"]["macro_f1"] for r in lab["runs"]
                               if r["model"] == "kin" and r["regime"] == old["regime"] and r["seed"] == old["seed"]))


# ---------------------------------------------------------------------------
# Tuning study (paper/review/ANALYSIS_PLAN_2026-10-30_tuning.md): each primary network's learning rate and
# epochs chosen on held-out training data; tuned and default models retrained in the same run.
TUNE_NETS = ["baseline", "baseline_hp", "no_residual", "physics", "wdcnn"]


def tuning():
    for p in ("p2", "p4"):
        res = load(os.path.join("results", "tuning", f"{p}_metrics.json"))
        if res is None:
            return
        s, fk = res["summary"], res["fold_key"]
        fam = {f: [r for r in s["contrasts"] if r["family"] == f] for f in ("tuning", "tuned-primary")}
        put(f"tune-{p}-npairs", fam["tuning"][0]["n"], "{:d}")
        put(f"tune-{p}-hours", res["minutes"] / 60)
        for f, rows in fam.items():
            k = f"tune-{p}-{f.replace('-', '')}"
            put(f"{k}-ntests", len(rows), "{:d}")
            put(f"{k}-nsig", sum(r["p_holm"] < 0.05 for r in rows), "{:d}")
        d = [r["delta"] for r in fam["tuning"]]
        put(f"tune-{p}-delta-min", min(d)); put(f"tune-{p}-delta-max", max(d))
        clean = [s["means"][f"{m}_tuned"]["clean"]["mean"] - s["means"][m]["clean"]["mean"] for m in TUNE_NETS]
        put(f"tune-{p}-clean-absmax", max(abs(c) for c in clean))
        tuned = [s["means"][f"{m}_tuned"]["clean"]["mean"] for m in TUNE_NETS]
        put(f"tune-{p}-nets-clean-min", min(tuned)); put(f"tune-{p}-nets-clean-max", max(tuned))
        chosen = sum(v for m in TUNE_NETS for v in s["recipes"][m].values())
        put(f"tune-{p}-nchoices", chosen, "{:d}")
        put(f"tune-{p}-ndefault", sum(s["recipes"][m]["0.001/15"] for m in TUNE_NETS), "{:d}")
        put(f"tune-{p}-nrecipes-min", min(sum(v > 0 for v in s["recipes"][m].values()) for m in TUNE_NETS), "{:d}")

        def vals(m, c):
            rs = sorted((r for r in res["runs"] if r["model"] == m), key=lambda r: (str(r[fk]), r["seed"]))
            return np.array([r["test"][c]["macro_f1"] for r in rs])
        for a, b, tag in (("physics", "baseline", "pac-cnn"), ("baseline_hp", "baseline", "hp-cnn")):
            row = next(r for r in fam["tuned-primary"] if (r["a"], r["b"], r["condition"]) == (f"{a}_tuned", f"{b}_tuned", "lowpass@0dB"))
            put(f"tune-{p}-{tag}-lp0-delta", row["delta"]); put(f"tune-{p}-{tag}-lp0-wins", row["a_wins"], "{:d}")
            put(f"tune-{p}-{tag}-lp0-pholm", rel_p(row["p_holm"]))
            dd = vals(a, "lowpass@0dB") - vals(b, "lowpass@0dB")
            put(f"tune-{p}-{tag}-lp0-default-delta", float(dd.mean())); put(f"tune-{p}-{tag}-lp0-default-wins", int((dd > 0).sum()), "{:d}")
        wd = [r for r in fam["tuned-primary"] if (r["a"], r["b"]) == ("physics_tuned", "wdcnn_tuned") and r["p_holm"] < 0.05]
        put(f"tune-{p}-pac-wdcnn-nsig", len(wd), "{:d}")
        if wd:
            put(f"tune-{p}-pac-wdcnn-absmin", min(abs(r["delta"]) for r in wd)); put(f"tune-{p}-pac-wdcnn-absmax", max(abs(r["delta"]) for r in wd))
        sigp = [r for r in fam["tuned-primary"] if r["p_holm"] < 0.05 and r["delta"] > 0 and r["a"] == "physics_tuned"]
        put(f"tune-{p}-pac-better-n", len(sigp), "{:d}")
    wd = [float(NUM[f"tune-{p}-pac-wdcnn-{e}"]) for p in ("p2", "p4") for e in ("absmin", "absmax")
          if f"tune-{p}-pac-wdcnn-{e}" in NUM]
    if wd:
        put("tune-pac-wdcnn-absmin", min(wd)); put("tune-pac-wdcnn-absmax", max(wd))
    put("tune-p4-above-chance", float(NUM["tune-p4-nets-clean-max"]) - float(NUM.get("pu-chance-realcv-f1", "nan")))


# ---------------------------------------------------------------------------
# TENT study (paper/review/ANALYSIS_PLAN_2026-10-30_tent.md): entropy minimisation at test time against AdaBN
# (family tent) and against no adaptation (family tent-base), the five batch-norm networks, lab runs.
LAB_TENT = os.path.join("results", "lab_tent")


def tent():
    sources = [("fs", "P2", os.path.join(LAB_TENT, "cwru", "robustness_metrics.json"))] + [
        (p.replace("_", ""), f"{'P4' if p == 'real_cv' else 'P3'}, {s.replace('_', r'\_')}",
         os.path.join(LAB_TENT, f"pu_{s}", f"paderborn_{p}_metrics.json"))
        for p in ("real_cv", "a2r") for s in PU_SETTINGS]
    rows, agg, clean_best, clean_base = [], {}, {}, {}

    def count(sel):
        better = [r["delta"] for r in sel if r["p_holm"] < 0.05 and r["delta"] > 0]
        worse = [r["delta"] for r in sel if r["p_holm"] < 0.05 and r["delta"] < 0]
        return better, worse

    for (key, label, path), s in zip(sources, [None] + PU_SETTINGS * 2):
        res = load(path)
        if res is None:
            return
        regimes = list((res.get("protocol") or res["header"])["regimes"])
        fam = {f: [r for reg in regimes for r in res["summary"]["contrasts"][reg] if r["family"] == f]
               for f in ("tent", "tent-base")}
        put("tent-ntests-per-regime", len(fam["tent"]) // len(regimes), "{:d}")
        cells = []
        for f, name, pick in (("tent", "all", lambda c: True), ("tent", "m5", lambda c: c.endswith("@-5dB")),
                              ("tent-base", "m5", lambda c: c.endswith("@-5dB")),
                              ("tent-base", "clean", lambda c: c == "clean")):
            sel = [r for r in fam[f] if pick(r["condition"])]
            better, worse = count(sel)
            a = agg.setdefault((key, f, name), {"n": 0, "better": [], "worse": [], "settings": set()})
            a["n"] += len(sel); a["better"] += better; a["worse"] += worse
            if better:
                a["settings"].add(s)
            cells.append(f"{len(better)} / {len(worse)}")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
        means = res["summary"]["means"]
        clean_best[(key, s)] = max(means[reg][f"{m}_tent"]["clean"]["macro_f1"]["mean"]
                                   for reg in regimes for m in TUNE_NETS)
        clean_base[(key, s)] = [means[reg][m]["clean"]["macro_f1"]["mean"] for reg in regimes for m in TUNE_NETS]
    write("tab_lab_tent.tex", "\n".join(rows) + "\n")
    for (key, f, name), a in agg.items():
        p = f"tent-{key}-{f.replace('-', '')}-{name}"
        put(f"{p}-ntests", a["n"], "{:d}")
        put(f"{p}-nbetter", len(a["better"]), "{:d}")
        put(f"{p}-nworse", len(a["worse"]), "{:d}")
        if a["better"]:
            put(f"{p}-gain-min", min(a["better"])); put(f"{p}-gain-max", max(a["better"]))
        if a["worse"]:
            put(f"{p}-loss-min", -max(a["worse"])); put(f"{p}-loss-max", -min(a["worse"]))
    # clean gains over no adaptation: where, and how far above random guessing the best TENT network gets there
    gains = agg[("a2r", "tent-base", "clean")]
    if gains["settings"]:
        put("tent-a2r-clean-gain-settings", " and ".join(sorted(x.replace("_", r"\_") for x in gains["settings"])))
        put("tent-a2r-clean-gain-best", max(clean_best[("a2r", x)] for x in gains["settings"]))
        base = [v for x in gains["settings"] for v in clean_base[("a2r", x)]]
        put("tent-a2r-clean-gain-base-min", min(base)); put("tent-a2r-clean-gain-base-max", max(base))
    put("tent-a2r-clean-best-max", max(v for (k, _), v in clean_best.items() if k == "a2r"))
    put("tent-a2r-above-chance", float(NUM["tent-a2r-clean-best-max"]) - float(NUM.get("pu-chance-a2r-f1", "nan")))


def published():
    """Clean-data accuracy on CWRU, for the comparison with published results (Hendriks et al. report
    accuracy, not macro-F1): P1 per model, P2 per network and training regime, and the drop from P1 to P2
    for the networks evaluated in both (P2 low-pass regime, the one P1 uses)."""
    b = load(os.path.join("results", "benchmark_metrics.json"))
    rb = load(os.path.join("results", "robustness_metrics.json"))
    if b is None or rb is None:
        return
    p1 = {m: np.mean([r["test"]["clean"]["uncalibrated"]["accuracy"] for r in b["runs"] if r["model"] == m])
          for m in sorted({r["model"] for r in b["runs"]})}
    nets = ["baseline", "baseline_hp", "baseline_lhp", "no_residual", "no_dual", "physics", "wdcnn", "resnet2d"]
    p2 = {(m, g): np.mean([r["test"]["clean"]["accuracy"] for r in rb["runs"] if r["model"] == m and r["regime"] == g])
          for m in nets for g in ("lowpass", "mixed")}
    put("pub-p1-clean-acc-min", min(p1.values()))
    put("pub-p1-clean-acc-max", max(p1.values()))
    put("pub-fs-nets-clean-acc-min", min(p2.values()))
    put("pub-fs-nets-clean-acc-max", max(p2.values()))
    for m in ("wdcnn", "resnet2d"):
        put(f"pub-fs-{m}-clean-acc-min", min(p2[(m, g)] for g in ("lowpass", "mixed")))
        put(f"pub-fs-{m}-clean-acc-max", max(p2[(m, g)] for g in ("lowpass", "mixed")))
    drops = [p1[m] - p2[(m, "lowpass")] for m in nets if m in p1]
    put("pub-drop-n", len(drops), "{}")
    put("pub-drop-min", min(drops))
    put("pub-drop-max", max(drops))


def write_numbers():
    lines = ["% Generated by paper/make_paper_assets.py -- do not edit by hand.", "\\makeatletter"]
    for k in sorted(NUM):
        lines.append(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{NUM[k]}}}")
    lines.append("\\makeatother")
    write("numbers.tex", "\n".join(lines) + "\n")
    print(f"[paper] wrote {len(NUM)} numbers, tables and figures to {GEN} and {FIG}")


if __name__ == "__main__":
    model_table()
    edge_numbers()
    vals_lolo = lolo()
    rb = fault_size()
    recall_figure(rb)
    protocol_figure(vals_lolo, rb)
    spectra_figure()
    pu = paderborn()
    paderborn_figure(pu)
    paderborn_sanity()
    measacc_table(pu, load(os.path.join("results", "paderborn_sanity.json")))
    # front-end contrasts pooled over the protocols that hold out physical bearings (P2-P4)
    for stat in ("ntests", "nsig"):
        parts = [NUM.get(f"{p}-filter-{stat}", TBD) for p in ("fs", "pu-realcv", "pu-a2r")]
        put(f"heldout-filter-{stat}", sum(map(int, parts)) if all(s.isdigit() for s in parts) else TBD, "{}")
        put(f"pu-filter-{stat}", sum(map(int, parts[1:])) if all(s.isdigit() for s in parts[1:]) else TBD, "{}")
    # secondary analyses (added models), one table over P2-P4; rows only for protocols that have them
    sec = [row for p in ("P2", "P4", "P3") for row in SECONDARY_TABLE.get(p, []) if len(SECONDARY_TABLE[p]) > 1]
    if sec:
        write("tab_secondary.tex", "\n".join(sec) + "\n")
    shortcut_numbers()
    sensitivity()
    fold_numbers()
    curve_numbers()
    dataset_numbers()
    lab_adabn()
    lab_folds()
    lab_settings()
    lab_reproducibility()
    tuning()
    tent()
    published()
    write_numbers()
