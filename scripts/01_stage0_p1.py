import sys
sys.path.insert(0, ".")
from src.grabmyo import build_session
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score as bacc

X1, y1 = build_session(1, 1, trials=range(1, 5))
X1t, y1t = build_session(1, 1, trials=range(5, 8))
lda = LDA().fit(X1, y1)

print("day 1 (held-out trials):", round(bacc(y1t, lda.predict(X1t)), 3))
for s in [2, 3]:
    Xs, ys = build_session(s, 1)
    print(f"session {s}:", round(bacc(ys, lda.predict(Xs)), 3))

from sklearn.preprocessing import StandardScaler

lda_n = LDA().fit(StandardScaler().fit_transform(X1), y1)
for s in [2, 3]:
    Xs, ys = build_session(s, 1)
    Xs_n = StandardScaler().fit_transform(Xs)
    print(f"session {s} renorm:", round(bacc(ys, lda_n.predict(Xs_n)), 3))