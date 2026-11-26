import sys
sys.path.insert(0, ".")
from src.grabmyo import build_session
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as bacc

for p in [1, 2, 3, 4, 5]:
    X1, y1 = build_session(1, p, trials=range(1, 5))
    sc1 = StandardScaler().fit(X1)
    lda = LDA().fit(sc1.transform(X1), y1)
    row = []
    for s in [2, 3]:
        Xc, _ = build_session(s, p, trials=[1])
        Xt, yt = build_session(s, p, trials=range(2, 8))
        scs = StandardScaler().fit(Xc)
        row.append(round(bacc(yt, lda.predict(scs.transform(Xt))), 2))
    print(f"P{p} firsttrial-renorm s2, s3:", row)