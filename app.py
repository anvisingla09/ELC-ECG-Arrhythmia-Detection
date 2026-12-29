import time, joblib, numpy as np, streamlit as st
import os
import wfdb

from ecg import *


if not os.path.exists("mitdb/200.dat"):
    os.makedirs("mitdb", exist_ok=True)

    wfdb.dl_database(
        "mitdb",
        dl_dir="mitdb",
        records=[str(r) for r in DS2]
    )
NAMES = {0:"Normal",1:"Supraventricular",2:"Ventricular",3:"Fusion"}
st.set_page_config(page_title="Live ECG monitor", layout="wide")
st.title("Real-time ECG arrhythmia monitor")
rec = st.sidebar.selectbox("Unseen patient record", DS2, index=DS2.index(200))
noise = st.sidebar.slider("Added noise (mV)", 0.0, 0.5, 0.0, 0.05)
speed = st.sidebar.slider("Replay speed", 1, 10, 2)
if st.sidebar.toggle("Start stream", value=True):
    model = joblib.load("model.joblib"); x = load(rec)[0]
    x = x + np.random.normal(0, noise, len(x))
    box = st.empty(); done = -1; log = []
    for end in range(3*FS, len(x), FS//2):
        t0 = time.perf_counter(); a = max(0, end-10*FS); z = bandpass(x[a:end]); d = detect(z)
        for i in range(1, len(d)-1):
            if a+d[i] > done + int(.25*FS) and d[i] >= 90 and end-(a+d[i]) > 144:
                f = features(z, d, i)
                if f is not None: done = a+d[i]; log.append((done/FS, int(model.predict([f])[0])))
        ms = (time.perf_counter()-t0)*1000
        with box.container():
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Heart rate (bpm)", f"{60*FS/np.diff(d[-8:]).mean():.0f}" if len(d) > 2 else "-")
            c2.metric("Beats classified", len(log)); c3.metric("Abnormal beats", sum(c != 0 for _, c in log)); c4.metric("Processing (ms)", f"{ms:.1f}")
            st.line_chart({"mV": z[-5*FS:]}, height=280)
            recent = [c for _, c in log[-10:]]
            if recent.count(2) >= 3: st.error("ALERT: 3 or more ventricular beats in the last 10")
            elif any(recent): st.warning("Abnormal beat in the last 10")
            else: st.success("Rhythm normal")
            st.table([{"time (s)": round(t,1), "class": NAMES[c]} for t, c in log[-5:][::-1]])
        time.sleep(0.5/speed)