import numpy as np, pandas as pd
pd.set_option("future.infer_string", False)
import wfdb
from scipy.signal import butter, filtfilt, find_peaks, resample
FS = 360
# Inter-patient split (de Chazal et al., 2004); paced records excluded
DS1 = [101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230]
DS2 = [100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234]
VAL = [108,114,207,223]
CLASSES = ["N","S","V","F"]
AAMI = {**{s:0 for s in "NLRej"}, **{s:1 for s in "AaJS"}, **{s:2 for s in "VE"}, "F":3}

def load(rec, lead=0):
    x = wfdb.rdrecord(f"mitdb/{rec}").p_signal[:, lead]
    a = wfdb.rdann(f"mitdb/{rec}", "atr")
    keep = [(s, AAMI[c]) for s, c in zip(a.sample, a.symbol) if c in AAMI]
    return x, np.array([k[0] for k in keep]), np.array([k[1] for k in keep])

def bandpass(x):
    b, a = butter(3, [0.5, 40], "bandpass", fs=FS)
    return filtfilt(b, a, x)

def features(x, r, i):
    """x: filtered signal, r: R-peak positions, i: beat index (needs r[i+1])."""
    w = x[r[i]-90 : r[i]+144]
    if i < 1 or i+1 >= len(r) or len(w) < 234: return None
    w = resample((w - w.mean()) / (w.std() + 1e-8), 60)
    pre, post = (r[i]-r[i-1])/FS, (r[i+1]-r[i])/FS
    local = np.diff(r[max(0, i-10):i+1]).mean()/FS
    return np.r_[w, pre, post, pre/local, post/local, pre/post]

def dataset(records, lead=0, distort=None):
    X, y = [], []
    for rec in records:
        x, r, lab = load(rec, lead)
        if distort: x = distort(x)
        x = bandpass(x)
        for i in range(len(r)):
            f = features(x, r, i)
            if f is not None: X.append(f); y.append(lab[i])
    return np.array(X), np.array(y)

def detect(x):
    """Simplified Pan-Tompkins R-peak detector on a filtered signal."""
    b, a = butter(2, [5, 15], "bandpass", fs=FS)
    e = np.convolve(np.gradient(filtfilt(b, a, x))**2, np.ones(54)/54, "same")
    p, _ = find_peaks(e, distance=int(0.25*FS), height=0.25*np.percentile(e, 98))
    return np.array([max(0,k-30) + np.argmax(np.abs(x[max(0,k-30):k+30])) for k in p], dtype=int)