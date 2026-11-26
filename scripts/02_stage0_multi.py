import sys
sys.path.insert(0, ".")
from src.grabmyo import build_session
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as bacc

for p in [1, 2, 3, 4, 5]:
    X1, y1 = build_session(1, p, trials=range(1, 5))
    X1t, y1t = build_session(1, p, trials=range(5, 8))
    lda = LDA().fit(X1, y1)
    lda_n = LDA().fit(StandardScaler().fit_transform(X1), y1)
    row = [round(bacc(y1t, lda.predict(X1t)), 2)]
    for s in [2, 3]:
        Xs, ys = build_session(s, p)
        row.append(round(bacc(ys, lda.predict(Xs)), 2))
        row.append(round(bacc(ys, lda_n.predict(StandardScaler().fit_transform(Xs))), 2))
    print(f"P{p} day1 / s2 static, renorm / s3 static, renorm:", row)