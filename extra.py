"""Extra checks used in the report: missing values and stronger regularisation."""
import json
import numpy as np, wfdb
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from ecg import *

R = {}
# Missing values in the raw signals of the 44 records used
R["missing"] = int(sum(np.isnan(wfdb.rdrecord(f"mitdb/{k}").p_signal).sum() for k in DS1 + DS2))
print("Missing samples:", R["missing"], flush=True)

Xtr, ytr = dataset([k for k in DS1 if k not in VAL]); Xv, yv = dataset(VAL)
tests = {
    "SVM, C=0.1": SVC(C=0.1, class_weight="balanced"),
    "SVM, C=1, gamma=0.005": SVC(C=1, gamma=0.005, class_weight="balanced"),
    "SVM, C=0.1, gamma=0.005": SVC(C=0.1, gamma=0.005, class_weight="balanced"),
    "Logistic Regression, C=0.001": LogisticRegression(C=0.001, class_weight="balanced", max_iter=3000),
    "Logistic Regression, C=0.0001": LogisticRegression(C=0.0001, class_weight="balanced", max_iter=3000),
}
R["reg"] = {}
for name, model in tests.items():
    m = make_pipeline(StandardScaler(), model).fit(Xtr, ytr)
    pt, pv = m.predict(Xtr), m.predict(Xv)
    R["reg"][name] = [f1_score(ytr, pt, average="macro"), accuracy_score(yv, pv),
                      f1_score(yv, pv, average="macro", labels=[0, 1, 2, 3], zero_division=0)]
    print(name, R["reg"][name], flush=True)
    json.dump(R, open("extra_results.json", "w"), indent=1)
