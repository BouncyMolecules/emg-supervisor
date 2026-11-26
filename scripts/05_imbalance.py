import sys
sys.path.insert(0, ".")
import numpy as np
from src.grabmyo import build_session
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as bacc

rng = np.random.default_rng(0)

def plain(Xc, X1, sc1, lda):
    s = StandardScaler().fit(Xc)
    return lambda X: s.transform(X)

def weighted(Xc, X1, sc1, lda):
    pred = lda.predict(sc1.transform(Xc))
    _, inv, cnt = np.unique(pred, return_inverse=True, return_counts=True)
    w = 1 / cnt[inv]
    mu = np.average(Xc, axis=0, weights=w)
    sd = np.sqrt(np.average((Xc - mu) ** 2, axis=0, weights=w))
    return lambda X: (X - mu) / sd

def robust(Xc, X1, sc1, lda):
    ratio = np.percentile(X1, 90, axis=0) / np.percentile(Xc, 90, axis=0)
    return lambda X: sc1.transform(X * ratio)

for p in [1, 2, 3, 4, 5]:
    X1, y1 = build_session(1, p, trials=range(1, 5))
    sc1 = StandardScaler().fit(X1)
    lda = LDA().fit(sc1.transform(X1), y1)
    for s in [2, 3]:
        Xc_all, yc_all = build_session(s, p, trials=[1])
        Xt, yt = build_session(s, p, trials=range(2, 8))
        res = {"plain": [], "weighted": [], "robust": []}
        for _ in range(20):
            keep = rng.choice(np.arange(1, 18), 8, replace=False)
            Xc = Xc_all[np.isin(yc_all, keep)]
            for name, f in [("plain", plain), ("weighted", weighted), ("robust", robust)]:
                tf = f(Xc, X1, sc1, lda)
                res[name].append(bacc(yt, lda.predict(tf(Xt))))
        print(f"P{p} s{s}:", {k: round(np.mean(v), 2) for k, v in res.items()})