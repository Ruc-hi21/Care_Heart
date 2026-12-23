"""Step 2: 20 normal and 20 V beats, from the Kaggle file and from the raw recordings in mV."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#e4e4e4"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def overlay(ax, beats, t, color, title):
    ax.plot(t, beats.T, color=color, lw=0.8, alpha=0.45)
    ax.plot(t, beats.mean(0), color=INK, lw=2, label="mean of the 20")
    ax.set_title(title, loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right")


def kaggle():
    a = pd.read_csv(ROOT.parent / "mitbih_train.csv", header=None, dtype=np.float32).to_numpy()
    x, y = a[:, :187], a[:, 187].astype(int)
    rng, t = np.random.default_rng(0), np.arange(187) * 8
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, sharex=True, layout="constrained")
    for i, (c, col, name) in enumerate([(0, BLUE, "Normal (N)"), (2, ORANGE, "Premature ventricular (V)")]):
        overlay(ax[i], x[rng.choice(np.where(y == c)[0], 20, replace=False)], t, col, name)
        ax[i].set_xlabel("Time after R peak (ms)")
    ax[0].set_ylabel("Scaled amplitude (0-1)")
    fig.savefig(ROOT / "results/figures/beats_kaggle.png", dpi=200)
    print("range of per-beat min / max:", x.min(1).min(), x.min(1).max(), x.max(1).min(), x.max(1).max())


def raw():
    from extract_beats import DS1, DS2, load_record
    segs, width, height, lab = [], [], [], []
    for rec in DS1 + DS2:
        sig, peaks, y = load_record(rec)
        for p, c in zip(peaks, y):
            if c in (0, 2) and p > 50 and p + 88 < len(sig):
                s = sig[p - 50:p + 88]
                s = s - np.median(s)
                q = np.abs(s[25:76])                       # +-200 ms around the annotated peak
                k = q.argmax()
                lo, hi = k, k
                while lo > 0 and q[lo - 1] > q[k] / 2: lo -= 1
                while hi < 50 and q[hi + 1] > q[k] / 2: hi += 1
                segs.append(s); width.append((hi - lo + 1) * 8); height.append(q[k]); lab.append(c)
    segs, width, height, lab = map(np.array, (segs, width, height, lab))
    st = {n: {"beats": int((lab == c).sum()), "median_width_ms": float(np.median(width[lab == c])),
              "median_height_mV": float(np.median(height[lab == c]))} for n, c in (("N", 0), ("V", 2))}
    (ROOT / "results/ecg/beat_shape.json").write_text(json.dumps(st, indent=1))
    print(st)
    rng, t = np.random.default_rng(0), np.arange(-50, 88) * 8
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, sharex=True, layout="constrained")
    for i, (c, col, name) in enumerate([(0, BLUE, "Normal (N)"), (2, ORANGE, "Premature ventricular (V)")]):
        overlay(ax[i], segs[rng.choice(np.where(lab == c)[0], 20, replace=False)], t, col, name)
        ax[i].set_xlabel("Time from annotated beat (ms)")
    ax[0].set_ylabel("Amplitude (mV)")
    fig.savefig(ROOT / "results/figures/beats_raw.png", dpi=200)


if __name__ == "__main__":
    {"kaggle": kaggle, "raw": raw}[sys.argv[1]]()
