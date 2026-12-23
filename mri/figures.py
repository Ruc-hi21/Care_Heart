"""Result figures for Part 2, drawn only from the saved result files."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results/mri", ROOT / "results/figures"
BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e4e4e4", "axes.axisbelow": True})
folds = [json.loads(p.read_text()) for p in sorted(RES.glob("heart_fold[0-9].json"))]

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
for f in folds:
    h = f["history"]
    ax[0].plot([r["epoch"] for r in h], [r["loss"] for r in h], color=BLUE, lw=0.7, alpha=0.6)
    v = [(r["epoch"], r["val_dice"]) for r in h if "val_dice" in r]
    ax[1].plot(*zip(*v), color=BLUE, lw=1.5, marker="o", ms=3)
ax[0].set(xlabel="Epoch", ylabel="Training Dice loss", ylim=(0, None))
ax[1].set(xlabel="Epoch", ylabel="Mean Dice on held-out scans", ylim=(0, 1))
fig.savefig(FIG / "heart_curves.png", dpi=200)

s = sorted((s for f in folds for s in f["scans"]), key=lambda s: s["dice"])
d = np.array([x["dice"] for x in s])
fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
ax.scatter(d, range(len(s)), s=45, color=BLUE, zorder=3)
ax.set_yticks(range(len(s)), [x["name"] for x in s])
ax.axvline(d.mean(), color=INK, lw=1.2)
ax.text(d.mean(), len(s) - 0.2, f"mean {d.mean():.3f}", ha="center", va="bottom", color=INK)
ax.set_xlabel("Dice, each scan scored by a model that did not train on it")
fig.savefig(FIG / "heart_dice.png", dpi=200)
print("n", len(d), "mean", d.mean().round(4), "sd", d.std(ddof=1).round(4), "min", d.min().round(3), "max", d.max().round(3),
      "HD95 median", np.median([x["hd95_mm"] for x in s]).round(1))
