"""Live dashboard of the lab runs, read from ~/pac/logs. Usage: python3 lab/progress_fig.py OUT.png | --live

With OUT.png each call also appends the current GPU state and run progress to logs/live_history.csv, so the
over-time panels fill in as lab/live_progress.sh redraws the figure every 30 s.
With --live it opens a window that redraws from the logs every 2 s and records nothing.
"""
import csv, re, sys, time, subprocess
from datetime import datetime
from pathlib import Path
import matplotlib
LIVE = "--live" in sys.argv
matplotlib.use("TkAgg" if LIVE else "Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

LOGS = Path(__file__).resolve().parent.parent / "logs"
HIST = LOGS / "live_history.csv"
INK, INK2, MUTED, GRID, SURF, TRACK = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb", "#e9e8e4"
PU_TOTAL = 640  # 10 CV folds x 2 seeds + 20 seeds on a2r, x 2 regimes x 8 trained networks

# name, log file, lane, colour (fixed categorical order, follows the run everywhere)
RUNS = [("CWRU (P2)", "lab_cwru.log", "A", "#2a78d6"),
        ("PU N15_M07_F10", "lab_pu_N15_M07_F10.log", "B", "#eb6834"),
        ("PU N09_M07_F10", "lab_pu_N09_M07_F10.log", "B", "#1baf7a"),
        ("PU N15_M01_F10", "lab_pu_N15_M01_F10.log", "A", "#eda100"),
        ("PU N15_M07_F04", "lab_pu_N15_M07_F04.log", "A", "#e87ba4")]
EPOCH = re.compile(r"^\s*(\S+) (\S+) seed (\d+) \| epoch (\d+)/(\d+) \| train loss ([\d.]+)", re.M)


def read_run(fname):
    """(fraction done, counter text, note, finished trainings [(network, final loss)], current curve)."""
    f = LOGS / fname
    if not f.exists():
        return 0.0, None, "queued", [], None
    text = f.read_text(errors="replace")
    pts = EPOCH.findall(text)
    finished = [(net, float(loss)) for net, _, _, e, n, loss in pts if e == n]
    curve = None
    if pts:
        key = pts[-1][:3]
        ep = [(int(e), float(l)) for *k, e, n, l in pts if tuple(k) == key]
        curve = (f"{key[0]} {key[1]} seed {key[2]}", ep[-int(ep[-1][0]):])
    if "Traceback" in text:
        return 0.0, None, "FAILED: see log", finished, curve
    m = re.findall(r"^\[(\d+)/(\d+)\].*ETA (\d+) min", text, re.M)
    if m:  # CWRU prints its own counter and ETA
        d, t, eta = map(int, m[-1])
        return d / t, f"{d}/{t} jobs", f"script ETA {eta} min", finished, curve
    return len(finished) / PU_TOTAL, f"{len(finished)}/{PU_TOTAL} trainings", "running", finished, curve


def render(fig, record, note):
    now = datetime.now()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")
    util, temp, mem, power = (float(x) for x in gpu)
    state = {name: read_run(fname) for name, fname, *_ in RUNS}

    if record:  # only the 30 s PNG loop records history, so the live window adds no extra rows
        new = not HIST.exists()
        with HIST.open("a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "gpu_util", "gpu_temp", "gpu_mem_mb", "gpu_power_w"] + [r[0] for r in RUNS])
            w.writerow([now.isoformat(timespec="seconds"), util, temp, mem, power]
                       + [f"{state[r[0]][0]:.4f}" for r in RUNS])
    hist = list(csv.DictReader(HIST.open())) if HIST.exists() else []
    if not hist:  # nothing recorded yet: plot the current reading alone
        hist = [dict(time=now.isoformat(timespec="seconds"), gpu_util=util, gpu_temp=temp,
                     **{r[0]: state[r[0]][0] for r in RUNS})]
    times = [datetime.fromisoformat(h["time"]) for h in hist]

    fig.clf()
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.28, left=0.13, right=0.97, top=0.88, bottom=0.06)
    fig.suptitle("PAC-1DCNN lab runs: live dashboard", x=0.02, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.02, 0.925, f"{now:%d %b %Y, %H:%M:%S}  ·  RTX A4000: {util:.0f}% busy, {temp:.0f} °C, "
             f"{mem/1024:.1f}/16 GB, {power:.0f}/140 W  ·  {note}", color=INK2, fontsize=10.5)


    def tidy(ax, title, grid_axis="y"):
        ax.set_facecolor(SURF)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        if grid_axis:
            ax.grid(axis=grid_axis, color=GRID, lw=0.8)
            ax.set_axisbelow(True)


    def time_axis(ax):
        loc = mdates.AutoDateLocator(minticks=3, maxticks=7)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))


    # 1. how far each run is
    ax = fig.add_subplot(gs[0, 0]); tidy(ax, "How far each run is", grid_axis=None)
    ys = list(range(len(RUNS)))[::-1]
    for y, (name, _, lane, color) in zip(ys, RUNS):
        frac, done, note, *_ = state[name]
        ax.barh(y, 1, height=0.4, color=TRACK)
        if frac > 0:
            ax.barh(y, max(frac, 0.004), height=0.4, color=color)
        ax.text(1.0, y + 0.26, f"{frac*100:.0f}%  ·  {done}  ·  {note}" if done else note,
                ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_yticks(ys, [f"{n}  ({l})" for n, _, l, _ in RUNS], color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(RUNS) - 0.1)
    ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"])
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)

    # 2. progress over time
    ax = fig.add_subplot(gs[0, 1]); tidy(ax, "Progress over time")
    for name, _, _, color in RUNS:
        vals = [float(h[name]) * 100 for h in hist]
        if max(vals) > 0:
            ax.plot(times, vals, color=color, lw=2, label=name)
            ax.annotate(f"{vals[-1]:.0f}%", (times[-1], vals[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK2)
    ax.set_ylabel("% done"); ax.set_ylim(0, None); time_axis(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # 3-4. GPU temperature and load over time (two panels, never two y-scales on one)
    ax = fig.add_subplot(gs[1, 0]); tidy(ax, "GPU temperature (°C)")
    ax.plot(times, [float(h["gpu_temp"]) for h in hist], color="#2a78d6", lw=2)
    ax.axhline(98, color=MUTED, lw=1, ls="--")
    ax.text(times[0], 98, " max safe 98 °C", va="bottom", fontsize=8, color=INK2)
    ax.set_ylim(30, 102); time_axis(ax)
    ax = fig.add_subplot(gs[1, 1]); tidy(ax, "GPU busy (%)")
    ax.plot(times, [float(h["gpu_util"]) for h in hist], color="#2a78d6", lw=2)
    ax.set_ylim(0, 105); time_axis(ax)

    # 5. the model each running lane is training now
    ax = fig.add_subplot(gs[2, 0]); tidy(ax, "Model being trained now (train loss per epoch)")
    for name, _, _, color in RUNS:
        curve = state[name][4]
        if not curve or state[name][2] == "queued":
            continue
        key, ep = curve
        xs, ls = zip(*ep)
        ls = [max(l, 1e-4) for l in ls]  # the log prints 4 decimals: 0.0000 is drawn at the 0.0001 floor
        ax.plot(xs, ls, color=color, lw=2, marker="o", ms=4, label=f"{name}: {key}")
    ax.set_yscale("log"); ax.set_ylim(8e-5, None); ax.set_xlim(0.5, 15.5); ax.set_xticks(range(1, 16))
    ax.set_xlabel("epoch (of 15)"); ax.set_ylabel("train loss (log)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # 6. final train loss of every finished training, per network (all runs so far)
    ax = fig.add_subplot(gs[2, 1]); tidy(ax, "Final train loss of each finished training", grid_axis="x")
    nets = ["baseline", "baseline_hp", "no_residual", "physics", "wdcnn", "baseline_lhp", "no_dual", "resnet2d"]
    for i, (name, _, _, color) in enumerate(RUNS):
        fin = state[name][3]
        for j, net in enumerate(nets):
            v = [max(l, 1e-4) for n, l in fin if n == net]
            if v:
                ax.scatter(v, [j + (i - 2) * 0.12] * len(v), s=14, color=color, alpha=0.6, linewidths=0,
                           label=name if j == 0 else None)
    ax.set_xscale("log"); ax.set_xlim(8e-5, None)
    ax.set_yticks(range(len(nets)), nets); ax.invert_yaxis(); ax.set_xlabel("final train loss (log)")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, fontsize=8, loc="lower right", markerscale=1.5)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig = plt.figure(figsize=(14, 9.5), facecolor=SURF)
if LIVE:
    fig.canvas.manager.set_window_title("PAC lab runs: live")
    while plt.fignum_exists(fig.number):  # closing the window ends the loop
        render(fig, record=False, note="live, updates every 2 s")
        plt.pause(2)
else:
    render(fig, record=True, note="redrawn every 30 s")
    fig.savefig(sys.argv[1], dpi=110, facecolor=SURF)
    print("saved", sys.argv[1])
