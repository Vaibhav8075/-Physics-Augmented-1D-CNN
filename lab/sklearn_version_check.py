"""
Does the scikit-learn version change the random-forest results?

The lab workstation installed newer libraries than the laptop behind the published results, and its
Kin-RF scores on Paderborn P3 were higher in every seed. This trains both forests for one P3 run
(N15_M07_F10, seed 0, low-pass training noise), scores them on clean test windows and appends the result,
with the library versions, to results/lab/sklearn_version_check.json. Run it once per scikit-learn
version, e.g. with another version first on PYTHONPATH:  PYTHONPATH=<dir with sklearn>:. python lab/sklearn_version_check.py
"""
import json
import os
import sys

sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy
import sklearn

from run_paderborn_study import windows, featurizer, full_score, A2R_TRAIN, A2R_TEST, TRAIN_STRIDE, TEST_STRIDE, FS
from run_robustness_study import train_rf, REGIMES

OUT = os.path.join("results", "lab", "sklearn_version_check.json")
SETTING, SEED, REGIME = "N15_M07_F10", 0, "lowpass"

X_tr, y_tr, m_tr = windows(A2R_TRAIN, [SETTING], TRAIN_STRIDE)
X_te, y_te, m_te = windows(A2R_TEST, [SETTING], TEST_STRIDE)
record = {"sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
          "protocol": "a2r", "setting": SETTING, "seed": SEED, "regime": REGIME, "condition": "clean"}
for key in ("kin", "rf"):
    rf = train_rf(X_tr, y_tr, REGIMES[REGIME], SEED, fs=FS, featurize=featurizer(key, m_tr))
    record[f"{key}_macro_f1"] = float(full_score(rf.predict_proba(featurizer(key, m_te)(X_te)), y_te, m_te)["macro_f1"])
    print(f"scikit-learn {sklearn.__version__}: {key} clean macro-F1 {record[f'{key}_macro_f1']:.2f}", flush=True)

saved = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else []
saved = [r for r in saved if r["sklearn"] != record["sklearn"]] + [record]
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(sorted(saved, key=lambda r: r["sklearn"]), fh, indent=1)
