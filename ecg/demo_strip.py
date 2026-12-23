"""Step 6: a hospital-monitor strip with a red tag on every beat the model flags.

The model is the one trained on the DS1 patients; the strips come from DS2
patients it has never seen. Strip choice is a fixed rule, not hand-picked: in each
record, the first 30 s window (after the first minute) holding 3 or more V beats.
Wrong and missed tags are drawn too.
"""
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from common import *
from extract_beats import DS2, FS, beats_from, load_record

GREEN, RED, AMBER, BG = "#3ddc84", "#ff4d4f", "#ffc53d", "#07130d"
info = json.loads((RES / "patients.json").read_text())["runs"]["unseen/simple+rr"][0]
model = MODELS["simple"](4, 2).to(DEVICE)
model.load_state_dict(torch.load(DATA / "data" / "checkpoints" / "unseen_simple+rr_0.pt", weights_only=True))


def draw(rec):
    sig, peaks, y = load_record(rec)
    x, rr, ok = beats_from(sig, peaks)
    usable = ok.copy()
    ok &= y < 4
    sel = ok[usable]
    f = ((rr[sel] - info["rr_mean"]) / info["rr_std"]).clip(-5, 5).astype(np.float32)
    pk, truth, pred = peaks[ok], y[ok], predict(model, x[sel], f).argmax(1)
    start = next((s for s in range(60 * FS, len(sig) - 30 * FS, 10 * FS)
                  if ((pk >= s) & (pk < s + 30 * FS) & (truth == 2)).sum() >= 3), None)
    if start is None:
        return None
    fig, axes = plt.subplots(3, 1, figsize=(13, 6.6), facecolor=BG, layout="constrained")
    w = sig[start:start + 30 * FS]
    lo, hi = np.percentile(w, 0.1), np.percentile(w, 99.9)
    pad = hi - lo
    n = dict(hit=0, false=0, missed=0, beats=0)
    for r, ax in enumerate(axes):
        a = start + r * 10 * FS
        t = np.arange(10 * FS) / FS + r * 10
        ax.set_facecolor(BG)
        ax.plot(t, sig[a:a + 10 * FS], color=GREEN, lw=1.3)
        ax.set(xlim=(t[0], t[0] + 10), ylim=(lo - 0.1 * pad, hi + 0.45 * pad), yticks=[])
        ax.set_xticks(range(r * 10, r * 10 + 11))
        ax.grid(color="#123524", lw=0.6)
        ax.tick_params(colors="#8fb8a0", length=0)
        [s.set_visible(False) for s in ax.spines.values()]
        for p, c, q in zip(pk, truth, pred):
            if not a <= p < a + 10 * FS:
                continue
            tx = (p - start) / FS
            n["beats"] += 1
            if q > 0:
                ax.axvspan(tx - 0.16, tx + 0.16, color=RED, alpha=0.22, lw=0)
                ax.text(tx, hi + 0.28 * pad, CLASSES[q], color="white", ha="center", va="center", fontsize=9,
                        fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc=RED, ec="none"))
                n["hit" if c > 0 else "false"] += 1
                if c == 0:
                    ax.text(tx, hi + 0.09 * pad, "expert: N", color=AMBER, ha="center", fontsize=7)
            elif c > 0:
                n["missed"] += 1
                ax.text(tx, hi + 0.09 * pad, f"missed {CLASSES[c]}", color=AMBER, ha="center", fontsize=7)
    axes[0].set_title(f"Record {rec}, lead II   |   {n['beats']} beats   |   {n['hit']} abnormal flagged, "
                      f"{n['missed']} missed, {n['false']} false alarms", color="#d9f7e5", loc="left", fontsize=11)
    axes[2].set_xlabel("Time (s)", color="#8fb8a0")
    fig.savefig(FIG / f"strip_{rec}.png", dpi=150, facecolor=BG)
    plt.close(fig)
    return n


if __name__ == "__main__":
    out = {r: draw(r) for r in ([int(v) for v in sys.argv[1:]] or DS2)}
    print({k: v for k, v in out.items() if v})
    (RES / "strips.json").write_text(json.dumps({k: v for k, v in out.items() if v}, indent=1))
