"""Single source of truth for experiment settings shared by every script."""
import os

DATA_DIR = "cwru_fault_data"
PROCESSED_DIR = "processed_data"
RESULTS_DIR = "results"

# Sensitivity check of the CWRU band limit. With the environment variable CWRU_VARIANT=sharp every
# CWRU recording is low-passed by a sharp elliptic filter instead of the band limit below: flat to
# SHARP_PASS_HZ and closed from SHARP_STOP_HZ, where the interference near 4.2 kHz begins (its
# lowest component lies near 4.03 kHz). It keeps most of the 3.6-4.0 kHz fault content that
# BAND_LIMIT_HZ removes. Its data and results go to separate folders; the main results are untouched.
CWRU_VARIANT = os.environ.get("CWRU_VARIANT", "")
if CWRU_VARIANT not in ("", "sharp"):
    raise ValueError(f"unknown CWRU_VARIANT {CWRU_VARIANT!r}; use 'sharp' or leave it unset")
if CWRU_VARIANT:
    PROCESSED_DIR = os.path.join(PROCESSED_DIR, CWRU_VARIANT)
    RESULTS_DIR = os.path.join(RESULTS_DIR, f"sensitivity_{CWRU_VARIANT}")
# PAC_RESULTS_DIR sends a run's results to its own folder, so several studies (for example one per
# Paderborn operating setting) can run side by side without overwriting each other or the main results.
RESULTS_DIR = os.environ.get("PAC_RESULTS_DIR", RESULTS_DIR)
SHARP_PASS_HZ = 3900
SHARP_STOP_HZ = 4000

CLASS_NAMES = ["Normal (Healthy)", "Inner Race Fault", "Ball Fault", "Outer Race Fault"]

SAMPLING_RATE_HZ = 12000
# Every CWRU recording is low-passed to this band limit (preprocess_data.py). The healthy
# recordings are decimated from 48 kHz, and their anti-aliasing filter rolls off from 4.8 kHz;
# without a common band limit that roll-off alone identifies the healthy class. The passband edge
# lies below 4 kHz so that the ~4.2 kHz interference line (Smith and Randall 2015, Sec. 6.1.1),
# which also marks healthy windows, is suppressed too (47 dB at 4.0 kHz, 73 dB at 4.2 kHz, after
# the zero-phase double pass). The fault recordings' strongest content above 2 kHz (2.8-3.5 kHz)
# stays in the passband; the 3.6-4.0 kHz content they lose is measured by cwru_shortcut_check.py.
BAND_LIMIT_HZ = 3600
WINDOW_SIZE = 1024
STRIDE = 256

# Fault sizes (mils) used by the original fixed split (train_and_evaluate.py,
# run_ablation_study.py). The cross-load benchmark (run_benchmark.py) uses all sizes.
LEGACY_FAULT_SIZES = [7]
ALL_LOADS = [0, 1, 2, 3]

# Cross-load split protocol
TRAIN_LOADS = [0, 1]
VAL_LOADS = [2]
TEST_LOADS = [3]

# Industrial impairment levels per split (train noise is re-sampled every epoch)
IMPAIRMENTS = {
    "train": {"snr_db": 15.0, "drift_prob": 0.4, "impulse_prob": 0.1},
    "val": {"snr_db": 10.0, "drift_prob": 0.6, "impulse_prob": 0.2},
    "test": {"snr_db": 8.0, "drift_prob": 0.85, "impulse_prob": 0.35},
}

# Fixed seeds so val/test impairments are identical across runs and models
VAL_NOISE_SEED = 1002
TEST_NOISE_SEED = 1003

EPOCHS = 15
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-3
DEFAULT_SEEDS = [0, 1, 2, 3, 4]

# Leave-one-load-out benchmark (run_benchmark.py)
BENCHMARK_SNR_DB = [None, 10.0, 5.0, 0.0, -5.0, -10.0]  # None = clean (no impairments)
BENCHMARK_NOISE_SEED = 2000
# The last CALIB_FRACTION of every training recording (in time) is held out for
# temperature calibration; one window-length gap prevents overlap with training windows.
CALIB_FRACTION = 0.2
