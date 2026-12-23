"""Cut single beats out of the raw MIT-BIH recordings, keeping the patient id.

Follows Kachuee et al. (2018): lead II, 125 Hz, a segment of 1.2 x the median
R-R interval starting at the R peak, scaled to 0-1 and zero-padded to 187
samples. Difference: the expert annotation gives the R-peak position instead of
the 0.9 amplitude threshold, so every beat keeps its cardiologist label.
"""
from math import gcd
import numpy as np
import wfdb
from scipy.signal import resample_poly
from common import MITDB, DATA

AAMI = {**dict.fromkeys("NLRej", 0), **dict.fromkeys("AaJS", 1), **dict.fromkeys("VE", 2), "F": 3,
        **dict.fromkeys("/fQ", 4)}
PACED = {102, 104, 107, 217}             # left out, as AAMI EC57 recommends
# Patient-wise split of de Chazal et al. (2004). Known flaw: 201 and 202 are the same man
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
FS, LEN = 125, 187


def load_record(rec):
    r = wfdb.rdrecord(str(MITDB / str(rec)))
    sig = r.p_signal[:, r.sig_name.index("MLII")]
    k = gcd(FS, r.fs)
    sig = resample_poly(sig, FS // k, r.fs // k).astype(np.float32)
    a = wfdb.rdann(str(MITDB / str(rec)), "atr")
    keep = [i for i, s in enumerate(a.symbol) if s in AAMI]
    peaks = np.round(a.sample[keep] * FS / r.fs).astype(int)
    return sig, peaks, np.array([AAMI[a.symbol[i]] for i in keep])


def beats_from(sig, peaks):
    """Return beats, two rhythm features per beat, and a mask of usable beats."""
    rr = np.diff(peaks)
    X, R, ok = [], [], np.zeros(len(peaks), bool)
    for i, p in enumerate(peaks):
        near = rr[(peaks[:-1] >= p - 5 * FS) & (peaks[:-1] < p + 5 * FS)]     # 10 s window
        if i == 0 or i == len(peaks) - 1 or len(near) == 0:
            continue
        T = np.median(near)
        n = int(min(1.2 * T, LEN))
        seg = sig[p:p + n]
        if len(seg) < n or np.ptp(seg) == 0:
            continue
        b = np.zeros(LEN, np.float32)
        b[:n] = (seg - seg.min()) / np.ptp(seg)
        X.append(b)
        R.append([rr[i - 1] / T, rr[i] / T])       # previous and next interval / typical interval
        ok[i] = True
    return np.array(X, np.float32), np.array(R, np.float32), ok


if __name__ == "__main__":
    assert not set(DS1) & set(DS2) and not PACED & set(DS1 + DS2) and len(DS1 + DS2) == 44
    X, R, Y, P = [], [], [], []
    for rec in DS1 + DS2:
        sig, peaks, y = load_record(rec)
        x, r, ok = beats_from(sig, peaks)
        X.append(x); R.append(r); Y.append(y[ok]); P.append(np.full(ok.sum(), rec))
    X, R, Y, P = map(np.concatenate, (X, R, Y, P))
    np.savez(DATA / "data" / "mitdb_beats.npz", x=X, rr=R, y=Y, rec=P)
    for n, s in (("DS1", DS1), ("DS2", DS2)):
        print(n, len(s), "records; beats per class N,S,V,F,Q:", np.bincount(Y[np.isin(P, s)], minlength=5))
