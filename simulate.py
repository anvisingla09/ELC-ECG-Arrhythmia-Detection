"""SYNTHETIC ECG test: beat shapes are artificial; only the heart rate follows a wearable graph."""
import json, joblib, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from ecg import *

# 1. Read the heart rate line from the graph (coloured pixels only)
im = np.array(Image.open("heart_rate_graph.jpeg").convert("RGB"), dtype=float)
hr = []
for col in range(495, 685):
    px = im[200:720, col]
    rows = np.where((px.max(1) - px.min(1) > 60) & (px.max(1) > 120))[0] + 200
    if len(rows): hr.append(210 - (np.median(rows) - 215) * (210 - 67) / (703 - 215))
hr = np.array(hr)
rates = hr[np.linspace(0, len(hr) - 1, 40).astype(int)]   # 40 points, 10 s each

# 2. Build an artificial P-QRS-T beat at each R-peak time
rng = np.random.RandomState(0)
times, t = [], 0.5
while t < 400:
    times.append(t)
    t += 60 / rates[int(t // 10)] * (1 + rng.normal(0, 0.02))
x = rng.normal(0, 0.02, 401 * FS); tt = np.arange(len(x)) / FS
for i, r in enumerate(times):
    rr = times[i] - times[i-1] if i else 0.6
    for amp, off, width in [(0.12, -0.16, 0.022), (-0.12, -0.028, 0.009), (1.2, 0, 0.011),
                            (-0.25, 0.03, 0.011), (0.3, 0.32 * np.sqrt(rr), 0.045)]:
        x += amp * np.exp(-0.5 * ((tt - r - off) / width) ** 2)

# 3. Same filter, detector, features and model as the app
z = bandpass(x); d = detect(z)
F = [f for f in (features(z, d, i) for i in range(len(d))) if f is not None]
counts = np.bincount(joblib.load("model.joblib").predict(F), minlength=4).tolist()
res = dict(hr_min=float(hr.min()), hr_max=float(hr.max()), made=len(times),
           detected=len(d), classified=len(F), N_S_V_F=counts)
print(res); json.dump(res, open("simulated_results.json", "w"))

fig, a = plt.subplots(2, 1, figsize=(8, 4.2))
a[0].plot(rates, "o-"); a[0].set_title("Heart rate read from the wearable graph")
a[0].set_ylabel("bpm"); a[0].set_xlabel("Segment (10 s each)")
a[1].plot(tt[:5*FS], x[:5*FS], lw=.8); a[1].set_title("SYNTHETIC ECG (not a recording)")
a[1].set_ylabel("mV"); a[1].set_xlabel("Time (s)")
plt.tight_layout(); plt.savefig("simulated.png", dpi=150)
