"""Shared ECG code: paths, models, training loop, metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent                       # the CSVs sit next to the repository
MITDB = DATA / "data" / "mitdb"
RES = ROOT / "results" / "ecg"
FIG = ROOT / "results" / "figures"
CLASSES = ["N", "S", "V", "F", "Q"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_kaggle(split):
    """Return (beats [n,187], labels [n]); parsed CSVs are cached as .npz."""
    cache = DATA / "data" / f"mitbih_{split}.npz"
    if not cache.exists():
        a = pd.read_csv(DATA / f"mitbih_{split}.csv", header=None, dtype=np.float32).to_numpy()
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, x=a[:, :187], y=a[:, 187].astype(np.int64))
    z = np.load(cache)
    return z["x"], z["y"]


class SimpleCNN(nn.Module):
    """Three Conv1D(32, 5) + MaxPool blocks, Dense(64), softmax output."""

    def __init__(self, n_classes=5, n_extra=0):
        super().__init__()
        layers, ch = [], 1
        for _ in range(3):
            layers += [nn.Conv1d(ch, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2)]
            ch = 32
        self.features = nn.Sequential(*layers, nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32 * 23 + n_extra, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x, extra=None):
        z = self.features(x[:, None])
        return self.head(z if extra is None else torch.cat([z, extra], 1))


class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(32, 32, 5, padding=2)
        self.c2 = nn.Conv1d(32, 32, 5, padding=2)
        self.pool = nn.MaxPool1d(5, 2)

    def forward(self, x):
        return self.pool(torch.relu(x + self.c2(torch.relu(self.c1(x)))))


class ResCNN(nn.Module):
    """Deeper network after Kachuee et al. (2018): five residual blocks."""

    def __init__(self, n_classes=5, n_extra=0):
        super().__init__()
        self.stem = nn.Conv1d(1, 32, 5, padding=2)
        self.blocks = nn.Sequential(*[ResBlock() for _ in range(5)])
        with torch.no_grad():
            n = self.blocks(self.stem(torch.zeros(1, 1, 187))).numel()
        self.head = nn.Sequential(nn.Linear(n + n_extra, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                                  nn.Linear(32, n_classes))

    def forward(self, x, extra=None):
        z = self.blocks(self.stem(x[:, None])).flatten(1)
        return self.head(z if extra is None else torch.cat([z, extra], 1))


MODELS = {"simple": SimpleCNN, "residual": ResCNN}


def train(name, x, y, n_classes, seed, extra=None, epochs=20, weighted=True, val=None, batch=256, lr=1e-3):
    """Train for a FIXED number of epochs; the final weights are used.

    No epoch is ever picked by looking at test data. `val` only produces curves.
    """
    torch.manual_seed(seed)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    n_extra = 0 if extra is None else extra.shape[1]
    model = MODELS[name](n_classes, n_extra).to(DEVICE)
    X, Y = torch.tensor(x, device=DEVICE), torch.tensor(y, device=DEVICE)
    E = None if extra is None else torch.tensor(extra, device=DEVICE)
    counts = np.bincount(y, minlength=n_classes)
    w = torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32, device=DEVICE) if weighted else None
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, fused=DEVICE == "cuda")
    steps = int(np.ceil(len(y) / batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    hist = []
    for ep in range(epochs):
        model.train()
        perm, tot = torch.randperm(len(Y), device=DEVICE, generator=g), 0.0
        for i in range(0, len(Y), batch):
            j = perm[i:i + batch]
            loss = loss_fn(model(X[j], None if E is None else E[j]), Y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach() * len(j)
        row = {"epoch": ep + 1, "train_loss": float(tot) / len(Y)}
        if val is not None:
            p = predict(model, val[0])
            row["val_accuracy"] = float((p.argmax(1) == val[1]).mean())
            row["val_macro_recall"] = metrics(val[1], p.argmax(1), n_classes)["macro_recall"]
        hist.append(row)
    return model, hist


@torch.no_grad()
def predict(model, x, extra=None):
    model.eval()
    out = []
    for i in range(0, len(x), 4096):
        e = None if extra is None else torch.tensor(extra[i:i + 4096], device=DEVICE)
        out.append(torch.softmax(model(torch.tensor(x[i:i + 4096], device=DEVICE), e), 1).cpu().numpy())
    return np.concatenate(out)


def metrics(y, p, n_classes):
    cm = confusion_matrix(y, p, labels=range(n_classes))
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    ab, fl = y > 0, p > 0
    return {"accuracy": float(np.trace(cm) / cm.sum()), "recall": rec.tolist(), "precision": prec.tolist(),
            "macro_recall": float(rec.mean()),
            "abnormal_recall": float((fl & ab).sum() / ab.sum()),       # abnormal beat given any abnormal tag
            "abnormal_precision": float((fl & ab).sum() / max(fl.sum(), 1)),
            "false_alarm_rate": float((fl & ~ab).sum() / (~ab).sum()),
            "confusion": cm.tolist()}
