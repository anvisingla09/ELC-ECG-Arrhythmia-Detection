import os, json, time, joblib, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import *
from ecg import *
os.makedirs("figs", exist_ok=True)
R = {}
def save(n): plt.tight_layout(); plt.savefig(f"figs/{n}.png", dpi=150); plt.close()
# EDA
x, r, lab = load(208); s = slice(0, 10*FS); t = np.arange(10*FS)/FS; m = r < 10*FS
plt.figure(figsize=(8,2.6)); plt.plot(t, x[s], lw=.7)
for k, l in zip(r[m], lab[m]): plt.plot(k/FS, x[k], "ro", ms=3); plt.text(k/FS, x[k]+.1, CLASSES[l], fontsize=8)
plt.xlabel("Time (s)"); plt.ylabel("mV"); plt.title("Record 208, lead MLII"); save("eda_signal")
plt.figure(figsize=(8,4.2))
plt.subplot(211); plt.plot(t, x[s], lw=.7); plt.title("Raw")
plt.subplot(212); plt.plot(t, bandpass(x)[s], lw=.7); plt.title("Band-pass 0.5-40 Hz"); plt.xlabel("Time (s)"); save("filtering")
f, P = welch(x, FS, nperseg=4096)
plt.figure(figsize=(8,2.5)); plt.semilogy(f, P); plt.xlabel("Hz"); plt.ylabel("PSD"); plt.title("Power spectrum, record 208 (raw)"); save("psd")
allr = [load(k) for k in DS1+DS2]
counts = np.bincount(np.concatenate([a[2] for a in allr]), minlength=4)
sig = np.concatenate([a[0] for a in allr]); rr = np.concatenate([np.diff(a[1])/FS for a in allr])
R["eda"] = dict(records=len(allr), counts=counts.tolist(), mean=float(sig.mean()), var=float(sig.var()), rms=float(np.sqrt((sig**2).mean())), rr=float(rr.mean()), hr=float(60/rr.mean()))
plt.figure(figsize=(6,2.6)); plt.bar(CLASSES, counts); plt.yscale("log"); plt.title("Beats per class (log scale)"); save("classes")
# Models: select on validation patients
Xtr, ytr = dataset([k for k in DS1 if k not in VAL]); Xv, yv = dataset(VAL); Xte, yte = dataset(DS2)
R["n"] = [len(ytr), len(yv), len(yte)]
def score(m, X, y):
    p = m.predict(X); return [accuracy_score(y,p), f1_score(y,p,average="macro",labels=[0,1,2,3],zero_division=0)]
models = {"Logistic Regression": LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000),
          "SVM (RBF)": SVC(C=1, class_weight="balanced"),
          "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=0)}
R["models"] = {}; fit = {}
for n, m in models.items():
    fit[n] = make_pipeline(StandardScaler(), m).fit(Xtr, ytr)
    R["models"][n] = dict(train=score(fit[n],Xtr,ytr), val=score(fit[n],Xv,yv))
    print(n, R["models"][n], flush=True)
best = max(fit, key=lambda n: R["models"][n]["val"][1]); R["best"] = best; M = fit[best]
joblib.dump(M, "model.joblib")
# training vs validation curve
fr = [.1,.25,.5,.75,1]; idx = np.random.RandomState(0).permutation(len(ytr)); tr, va, tra, vaa = [], [], [], []
for q in fr:
    j = idx[:int(q*len(idx))]; c = make_pipeline(StandardScaler(), type(models[best])(**models[best].get_params())).fit(Xtr[j], ytr[j])
    s_tr, s_va = score(c, Xtr[j], ytr[j]), score(c, Xv, yv)
    tra.append(s_tr[0]); vaa.append(s_va[0]); tr.append(s_tr[1]); va.append(s_va[1])
R["curve"] = [tr, va]; R["curve_acc"] = [tra, vaa]
plt.figure(figsize=(6,3)); n_ = [int(q*len(idx)) for q in fr]; plt.plot(n_, tr, "o-", label="Training"); plt.plot(n_, va, "o-", label="Validation"); plt.xlabel("Training beats"); plt.ylabel("Macro F1"); plt.ylim(0,1); plt.legend(); save("curve")
plt.figure(figsize=(6,3)); plt.plot(n_, tra, "o-", label="Training"); plt.plot(n_, vaa, "o-", label="Validation"); plt.xlabel("Training beats"); plt.ylabel("Accuracy"); plt.ylim(0,1); plt.legend(); save("curve_acc")
# Unseen patients
p = M.predict(Xte)
R["test"] = dict(acc=accuracy_score(yte,p), f1=f1_score(yte,p,average="macro"), baseline=float((yte==0).mean()),
   rep=classification_report(yte,p,target_names=CLASSES,output_dict=True,zero_division=0))
ConfusionMatrixDisplay.from_predictions(yte,p,display_labels=CLASSES,cmap="Blues",colorbar=False); save("cm")
# Experiments
rng = np.random.RandomState(1); T = lambda x: np.arange(len(x))/FS
ex = {"Clean (baseline)":{}, "Gaussian noise, 0.1 mV":dict(distort=lambda x: x+rng.normal(0,.1,len(x))),
 "Gaussian noise, 0.3 mV":dict(distort=lambda x: x+rng.normal(0,.3,len(x))),
 "Baseline wander, 0.3 Hz":dict(distort=lambda x: x+.5*np.sin(2*np.pi*.3*T(x))),
 "50 Hz mains interference":dict(distort=lambda x: x+.2*np.sin(2*np.pi*50*T(x))),
 "Amplitude halved":dict(distort=lambda x: x*.5), "Inverted signal":dict(distort=lambda x: -x),
 "Different lead (2nd channel)":dict(lead=1)}
R["exp"] = {}
for n, kw in ex.items():
    X, y = dataset(DS2, **kw); q = M.predict(X); R["exp"][n] = [accuracy_score(y,q), f1_score(y,q,average="macro")] + recall_score(y,q,average=None,labels=[1,2],zero_division=0).tolist()
# unrelated inputs
from ecg import detect
for n, z in {"Random noise":rng.normal(0,1,60*FS), "1 Hz sine wave":np.sin(2*np.pi*np.arange(60*FS)/FS)}.items():
    z = bandpass(z); d = detect(z); F = [features(z,d,i) for i in range(len(d))]; F = [f for f in F if f is not None]
    R.setdefault("junk",{})[n] = [len(F), np.bincount(M.predict(F), minlength=4).tolist() if F else []]
# real-time: own detector, rolling 10 s buffer
def stream(rec, seconds):
    x, r, lab = load(rec); done = -1; out = []; lat = []
    for end in range(FS, min(len(x), seconds*FS), FS//2):
        t0 = time.perf_counter(); a = max(0, end-10*FS); z = bandpass(x[a:end]); d = detect(z)
        for i in range(1, len(d)-1):
            if a+d[i] > done + int(.25*FS) and d[i] >= 90 and end-(a+d[i]) > 144:
                f = features(z, d, i)
                if f is not None: done = a+d[i]; out.append((done, int(M.predict([f])[0]), (end-done)/FS))
        lat.append((time.perf_counter()-t0)*1000)
    return r, lab, out, lat
hit=tot=fp=cor=0; lat=[]; delay=[]
for rec in DS2:
    r, lab, out, l = stream(rec, 300); lat += l
    ref = [(k,c) for k,c in zip(r,lab) if 3*FS < k < 295*FS]; o = [v for v in out if 3*FS < v[0] < 295*FS]
    for k,c in ref:
        tot += 1; near = [v for v in o if abs(v[0]-k) <= .15*FS]
        if near: hit += 1; cor += near[0][1]==c; delay.append(near[0][2])
    fp += sum(not np.any(np.abs(r-v[0]) <= .15*FS) for v in o)
R["rt"] = dict(sens=hit/tot, ppv=hit/(hit+fp), e2e=cor/tot, beats=tot, lat=float(np.mean(lat)), p95=float(np.percentile(lat,95)), delay=float(np.median(delay)))
json.dump(R, open("results.json","w"), indent=1, default=float)