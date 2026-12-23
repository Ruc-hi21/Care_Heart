"""Part 1 on the Kaggle split: baseline CNN, no-weights ablation, deeper CNN; 3 seeds each.

Runs are independent, so two are trained side by side.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from common import *

CONFIGS = {"simple": ("simple", True), "simple_unweighted": ("simple", False), "residual": ("residual", True)}


def job(a):
    tag, seed = a
    torch.set_num_threads(2)
    done = DATA / 'data' / 'runs' / f'kaggle_{tag}_{seed}.json'
    if done.exists():                    # finished in an earlier, interrupted session
        return json.loads(done.read_text())
    x, y = load_kaggle("train")
    xt, yt = load_kaggle("test")
    xa, xv, ya, yv = train_test_split(x, y, test_size=0.1, stratify=y, random_state=0)
    t = time.time()
    m, h = train(CONFIGS[tag][0], xa, ya, 5, seed, weighted=CONFIGS[tag][1], val=(xv, yv))
    r = metrics(yt, predict(m, xt).argmax(1), 5)
    r.update(seed=seed, history=h, seconds=time.time() - t, parameters=sum(p.numel() for p in m.parameters()))
    torch.save(m.state_dict(), DATA / "data" / "checkpoints" / f"kaggle_{tag}_{seed}.pt")
    done.parent.mkdir(exist_ok=True)
    done.write_text(json.dumps(r))
    return r


if __name__ == "__main__":
    (DATA / "data" / "checkpoints").mkdir(exist_ok=True)
    x, _ = load_kaggle("train")
    seen = {b.tobytes() for b in x}
    out = {"duplicate_test_beats": sum(b.tobytes() in seen for b in load_kaggle("test")[0]), "runs": {}}
    jobs = [(t, s) for t in CONFIGS for s in range(3)]
    with ProcessPoolExecutor(2) as ex:
        for (tag, seed), r in zip(jobs, ex.map(job, jobs)):
            out["runs"].setdefault(tag, []).append(r)
            print(f"{tag:18s} seed {seed} {r['seconds']:.0f}s acc {r['accuracy']:.4f} recall", np.round(r["recall"], 3),
                  "precision", np.round(r["precision"], 3), flush=True)
    (RES / "kaggle.json").write_text(json.dumps(out, indent=1))
    print("test beats that also occur in train:", out["duplicate_test_beats"])
