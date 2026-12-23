"""Part 2: MONAI's spleen notebook moved to Task02_Heart (left atrium, 20 MRI scans).

Same U-Net, loss, optimiser, learning rate, patch size and sliding-window inference as
the notebook. Changes, each because the data changed:
  * intensity: the notebook clips to -57..164 Hounsfield units, a CT scale. MRI has no
    fixed unit, so each scan is scaled by its own percentiles instead (--ct-window
    keeps the notebook's version, to show what happens).
  * padding: at 2 mm spacing the heart scans are under 96 slices deep, less than one training
    patch, and the notebook stops with an error. Training scans are zero-padded to 96.
  * validation: 5-fold cross-validation, so all 20 scans are tested once. The final
    epoch is used; no checkpoint is chosen by its validation score.
  * mixed precision, and cached scans kept on the GPU, for speed.
"""
import argparse
import glob
import json
import time
from pathlib import Path
import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, decollate_batch, Dataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.transforms import (AsDiscrete, Compose, CropForegroundd, EnsureChannelFirstd, EnsureTyped, LoadImaged,
                              Orientationd, RandCropByPosNegLabeld, ScaleIntensityRanged,
                              ScaleIntensityRangePercentilesd, SpatialPadd, Spacingd)
from monai.utils import set_determinism

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "heart" / "Task02_Heart"
OUT = ROOT / "results" / "mri"
CKPT = ROOT.parent / "data" / "checkpoints"
DEV = torch.device("cuda")


def files():
    im = sorted(glob.glob(str(DATA / "imagesTr" / "la_*.nii.gz")))
    lb = sorted(glob.glob(str(DATA / "labelsTr" / "la_*.nii.gz")))
    assert len(im) == len(lb) == 20 and [Path(a).name for a in im] == [Path(b).name for b in lb]
    return [{"image": a, "label": b, "name": Path(a).name[:-7]} for a, b in zip(im, lb)]


def base(ct_window):
    k = ["image", "label"]
    scale = (ScaleIntensityRanged("image", -57, 164, 0.0, 1.0, clip=True) if ct_window else
             ScaleIntensityRangePercentilesd("image", 1, 99, 0.0, 1.0, clip=True))
    return [LoadImaged(k), EnsureChannelFirstd(k), scale, CropForegroundd(k, source_key="image", allow_smaller=True),
            Orientationd(k, axcodes="RAS"), Spacingd(k, pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest"))]


def net():
    return UNet(spatial_dims=3, in_channels=1, out_channels=2, channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
                num_res_units=2, norm=Norm.BATCH).to(DEV)


def infer(model, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return sliding_window_inference(x, (160, 160, 160), 1, model).float()


def run_fold(fold, epochs, ct_window, val_every):
    set_determinism(0)
    allf = files()
    order = np.random.default_rng(0).permutation(20)
    va = [allf[i] for i in sorted(order[fold * 4:fold * 4 + 4])]
    tr = [f for f in allf if f not in va]
    to_gpu = [SpatialPadd(["image", "label"], (96, 96, 96)), EnsureTyped(["image", "label"], device=DEV)]
    crop = [RandCropByPosNegLabeld(["image", "label"], label_key="label", spatial_size=(96, 96, 96), pos=1, neg=1,
                                   num_samples=4, image_key="image", image_threshold=0)]
    tl = DataLoader(CacheDataset(tr, Compose(base(ct_window) + to_gpu + crop), progress=False), batch_size=2,
                    shuffle=True, num_workers=0)
    vds = CacheDataset(va, Compose(base(ct_window)), progress=False)
    model, loss_fn = net(), DiceLoss(to_onehot_y=True, softmax=True)
    opt = torch.optim.Adam(model.parameters(), 1e-4)
    scaler = torch.amp.GradScaler("cuda")
    pp, pl = AsDiscrete(argmax=True, to_onehot=2), AsDiscrete(to_onehot=2)

    def validate(full=False):
        model.eval()
        dice, hd = DiceMetric(include_background=False), HausdorffDistanceMetric(include_background=False, percentile=95)
        for d in vds:
            p = pp(infer(model, d["image"][None].to(DEV))[0])[None].cpu()
            g = pl(d["label"])[None].cpu()
            dice(p, g)
            if full:
                hd(p, g, spacing=(1.5, 1.5, 2.0))
        return dice.get_buffer().flatten().tolist(), hd.get_buffer().flatten().tolist() if full else None

    hist, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for b in tl:
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(b["image"].as_tensor())
            loss = loss_fn(out.float(), b["label"].as_tensor())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        row = {"epoch": ep, "loss": tot / len(tl)}
        if ep % val_every == 0 or ep == epochs:
            row["val_dice"] = float(np.mean(validate()[0]))
            print(f"fold {fold} epoch {ep} loss {row['loss']:.3f} dice {row['val_dice']:.3f} "
                  f"{(time.time() - t0) / ep:.2f}s/epoch peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        hist.append(row)
    dice, hd = validate(full=True)
    tag = f"{'ct_' if ct_window else ''}fold{fold}"
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPT / f"heart_{tag}.pt")
    res = {"fold": fold, "epochs": epochs, "ct_window": ct_window, "seconds": time.time() - t0, "history": hist,
           "scans": [{"name": v["name"], "dice": a, "hd95_mm": h} for v, a, h in zip(va, dice, hd)]}
    (OUT / f"heart_{tag}.json").write_text(json.dumps(res, indent=1))
    print(tag, [(s["name"], round(s["dice"], 3), round(s["hd95_mm"], 1)) for s in res["scans"]], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--ct-window", action="store_true")
    a = ap.parse_args()
    for f in a.folds:
        run_fold(f, a.epochs, a.ct_window, a.val_every)
