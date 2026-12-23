"""Result figures for Part 1, drawn only from the saved result files."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results/ecg", ROOT / "results/figures"
C = ["#257de0", "#f47230", "#00b894"]
INK = "#191919"
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#9cc6f5", "#257de0", "#0b3a75"])
CLS = ["N", "S", "V", "F", "Q"]
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e4e4e4", "axes.axisbelow": True})
K = json.loads((RES / "kaggle.json").read_text())["runs"]
P = json.loads((RES / "patients.json").read_text()) if (RES / "patients.json").exists() else None


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def confusion(ax, runs, title, labels):
    cm = np.mean([r["confusion"] for r in runs], 0)
    n = cm / cm.sum(1, keepdims=True)
    ax.imshow(n, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(n)):
        for j in range(len(n)):
            ax.text(j, i, f"{n[i, j] * 100:.1f}", ha="center", va="center", color="white" if n[i, j] > 0.5 else INK)
    ax.set(xticks=range(len(n)), yticks=range(len(n)), xticklabels=labels, xlabel="Predicted class",
           yticklabels=[f"{l} ({int(c):,})" for l, c in zip(labels, cm.sum(1))], ylabel="Expert label (beats)")
    ax.set_title(title, loc="left")
    ax.grid(False)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]


def bars(ax, groups, labels, metric="recall"):
    w = 0.8 / len(groups)
    for g, (name, runs) in enumerate(groups):
        v = np.array([r[metric] for r in runs]) * 100
        x = np.arange(len(labels)) + (g - (len(groups) - 1) / 2) * w
        ax.bar(x, v.mean(0), w * 0.92, color=C[g], label=name)
        ax.errorbar(x, v.mean(0), [v.mean(0) - v.min(0), v.max(0) - v.mean(0)], fmt="none", ecolor=INK, elinewidth=1)
        for a, b, t in zip(x, v.max(0), v.mean(0)):
            ax.text(a, b + 1.5, f"{t:.1f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(f"{metric.capitalize()} (%)")


fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
confusion(ax[0], K["simple"], "3-block CNN", CLS)
confusion(ax[1], K["residual"], "Residual CNN", CLS)
save(fig, "kaggle_confusion")

fig, ax = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
g = [("3-block CNN, class weights", K["simple"]), ("3-block CNN, no weights", K["simple_unweighted"]),
     ("Residual CNN, class weights", K["residual"])]
bars(ax[0], g, CLS)
bars(ax[1], g, CLS, "precision")
ax[0].legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "kaggle_recall")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
for i, (n, t) in enumerate([("simple", "3-block CNN"), ("residual", "Residual CNN")]):
    for k, r in enumerate(K[n]):
        e = [h["epoch"] for h in r["history"]]
        ax[0].plot(e, [h["train_loss"] for h in r["history"]], color=C[i], lw=1.5, label=t if k == 0 else None)
        ax[1].plot(e, [h["val_macro_recall"] * 100 for h in r["history"]], color=C[i], lw=1.5)
ax[0].set(xlabel="Epoch", ylabel="Weighted training loss", xticks=range(0, 21, 5))
ax[1].set(xlabel="Epoch", ylabel="Validation macro recall (%)", xticks=range(0, 21, 5))
ax[0].legend(frameon=False)
save(fig, "kaggle_curves")

if P:
    R, L4 = P["runs"], CLS[:4]
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    g = [("Same patients in train and test", R["mixed/simple"]), ("Unseen patients", R["unseen/simple"]),
         ("Unseen patients + rhythm features", R["unseen/simple+rr"])]
    bars(ax[0], g, L4)
    bars(ax[1], g, L4, "precision")
    ax[0].legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "patients_recall")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    confusion(ax[0], R["unseen/simple"], "Unseen patients, beat shape only", L4)
    confusion(ax[1], R["unseen/simple+rr"], "Unseen patients, shape + rhythm", L4)
    save(fig, "patients_confusion")
