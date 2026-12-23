"""Step 8: MRI slice in blue-grey, model probability as a red-yellow heatmap, expert outline in white.

Each scan is drawn with the fold model that did NOT train on it.
"""
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from monai.transforms import Compose
from heart import CKPT, DEV, OUT, ROOT, base, files, infer, net

BLUEGREY = LinearSegmentedColormap.from_list("bg", ["#05080d", "#2b3d52", "#7b93ab", "#e8eff6"])
HEAT = LinearSegmentedColormap.from_list("ry", ["#b30000", "#ff3b00", "#ffb300", "#fff176"])


def predict_scan(name, ct=False):
    pre = "ct_" if ct else ""
    for p in sorted(OUT.glob(f"heart_{pre}fold[0-9].json")):
        r = json.loads(p.read_text())
        hit = [s for s in r["scans"] if s["name"] == name]
        if hit:
            break
    m = net()
    m.load_state_dict(torch.load(CKPT / f"heart_{pre}fold{r['fold']}.pt", weights_only=True))
    m.eval()
    d = Compose(base(ct))(next(f for f in files() if f["name"] == name))
    prob = torch.softmax(infer(m, d["image"][None].to(DEV)), 1)[0, 1].cpu().numpy()
    return np.asarray(d["image"][0]), np.asarray(d["label"][0]) > 0, prob, hit[0]["dice"]


def panel(ax, img, prob=None, gt=None):
    ax.imshow(img.T, cmap=BLUEGREY, origin="lower", vmin=0, vmax=1)
    h = None
    if prob is not None:
        h = ax.imshow(np.ma.masked_less(prob, 0.5).T, cmap=HEAT, origin="lower", vmin=0.5, vmax=1, alpha=0.65)
    if gt is not None:
        ax.contour(gt.T, [0.5], colors="white", linewidths=1.1)
    ax.axis("off")
    return h


if __name__ == "__main__":
    scans = sorted((s for p in OUT.glob("heart_fold[0-9].json") for s in json.loads(p.read_text())["scans"]),
                   key=lambda s: s["dice"])
    picks = [("Best", scans[-1]), ("Median", scans[len(scans) // 2]), ("Worst", scans[0])]
    fig, ax = plt.subplots(3, 3, figsize=(10, 10.4), layout="constrained")
    for r, (tag, s) in enumerate(picks):
        img, gt, prob, dice = predict_scan(s["name"])
        z = gt.sum((0, 1)).argmax()                       # slice where the expert atrium is largest
        panel(ax[r, 0], img[..., z])
        h = panel(ax[r, 1], img[..., z], prob[..., z])
        panel(ax[r, 2], img[..., z], prob[..., z], gt[..., z])
        ax[r, 0].set_title(f"{tag}: {s['name']}, Dice {dice:.3f}", loc="left", fontsize=11)
        if r == 0:
            ax[0, 1].set_title("Model", loc="left", fontsize=11)
            ax[0, 2].set_title("Model + expert outline (white)", loc="left", fontsize=11)
        if tag == "Median":
            f2, a2 = plt.subplots(figsize=(6, 6), layout="constrained")
            panel(a2, img[..., z], prob[..., z])
            f2.savefig(ROOT / "results/figures/heart_overlay_hero.png", dpi=200)
            f3, a3 = plt.subplots(2, 4, figsize=(12, 6.2), layout="constrained")
            zs = np.linspace(*np.where(gt.any((0, 1)))[0][[0, -1]], 10).round().astype(int)[1:-1]
            for a, q in zip(a3.flat, zs):
                panel(a, img[..., q], prob[..., q], gt[..., q])
                a.set_title(f"slice {q}", fontsize=9)
            f3.savefig(ROOT / "results/figures/heart_slices.png", dpi=170)
    fig.colorbar(h, ax=ax[:, 1:], location="bottom", shrink=0.5, label="Model probability of left atrium")
    fig.savefig(ROOT / "results/figures/heart_overlay.png", dpi=170)
