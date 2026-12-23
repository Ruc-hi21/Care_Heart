"""Same beats, same models, two ways to split them.

mixed : beats shuffled, so a patient's beats land in train AND test (as on Kaggle)
unseen: train on the DS1 patients, test on the DS2 patients
`+rr` adds two rhythm numbers per beat (previous / next R-R interval).
Q is dropped: once paced records are excluded only 15 Q beats remain.
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from common import *
from extract_beats import DS1, DS2

TAGS = [f"{s}/{n}{r}" for s in ("mixed", "unseen") for n in ("simple", "residual") for r in ("", "+rr")]


def load():
    z = np.load(DATA / "data" / "mitdb_beats.npz")
    k = z["y"] < 4
    x, rr, y, rec = z["x"][k], z["rr"][k], z["y"][k], z["rec"][k]
    d1, d2 = np.isin(rec, DS1), np.isin(rec, DS2)
    mixed = train_test_split(np.arange(len(y)), train_size=int(d1.sum()), stratify=y, random_state=0)
    splits = {"mixed": mixed, "unseen": (np.where(d1)[0], np.where(d2)[0])}
    assert not set(rec[splits["unseen"][0]]) & set(rec[splits["unseen"][1]])
    return x, rr, y, rec, splits


def job(a):
    tag, seed = a
    torch.set_num_threads(2)
    done = DATA / 'data' / 'runs' / f'{tag.replace("/", "_")}_{seed}.json'
    if done.exists():                    # finished in an earlier, interrupted session
        return json.loads(done.read_text())
    x, rr, y, rec, splits = load()
    split, rest = tag.split("/")
    tr, te = splits[split]
    mu, sd = rr[tr].mean(0), rr[tr].std(0)
    f = lambda i: ((rr[i] - mu) / sd).clip(-5, 5).astype(np.float32) if rest.endswith("+rr") else None
    m, h = train(rest.replace("+rr", ""), x[tr], y[tr], 4, seed, extra=f(tr))
    p = predict(m, x[te], f(te)).argmax(1)
    r = metrics(y[te], p, 4)
    r.update(seed=seed, history=h, rr_mean=mu.tolist(), rr_std=sd.tolist())
    if split == "unseen":
        r["per_record"] = {int(q): metrics(y[te][rec[te] == q], p[rec[te] == q], 4)["confusion"] for q in DS2}
    torch.save(m.state_dict(), DATA / "data" / "checkpoints" / f"{tag.replace('/', '_')}_{seed}.pt")
    done.parent.mkdir(exist_ok=True)
    done.write_text(json.dumps(r))
    return r


if __name__ == "__main__":
    np.seterr(all="ignore")
    y, splits = load()[2], load()[4]
    out = {"counts": {s: {"train": np.bincount(y[a]).tolist(), "test": np.bincount(y[b]).tolist()}
                      for s, (a, b) in splits.items()}, "runs": {}}
    jobs = [(t, s) for t in TAGS for s in range(3)]
    with ProcessPoolExecutor(2) as ex:
        for (tag, _), r in zip(jobs, ex.map(job, jobs)):
            out["runs"].setdefault(tag, []).append(r)
            if len(out["runs"][tag]) == 3:
                g = out["runs"][tag]
                print(f"{tag:20s} acc {np.mean([r['accuracy'] for r in g]):.3f} recall NSVF",
                      np.round(np.mean([r["recall"] for r in g], 0), 3), "precision",
                      np.round(np.mean([r["precision"] for r in g], 0), 3), flush=True)
    (RES / "patients.json").write_text(json.dumps(out, indent=1))
