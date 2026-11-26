"""Label-free renormalisation supervisor (used by scripts/06_supervisor_p1p3.py).

Leakage rule, enforced by structure:
  - The supervisor only ever sees a CalibInput (unlabelled calibration windows),
    a DayOneRef (statistics of the labelled training day) and the FrozenDecoder.
  - CalibInput has no label field and rejects one. Evaluation labels live only in
    EvalSet and are read only by score_case() / true_outcome(), after indicators exist.
"""
from dataclasses import dataclass, fields
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_CH = 28                  # channels after KEEP
K = 17                     # gestures, 17 = rest
RENORM, DO_NOT, ABSTAIN = "RENORMALISE", "DO_NOT_RENORMALISE", "ABSTAIN"
OUTCOMES = ["RESTORES", "P1_INSUFFICIENT", "P3_HARMFUL", "NO_EFFECT", "INTERVENTION_UNNECESSARY"]
OPTIMAL = {"RESTORES": RENORM, "P1_INSUFFICIENT": RENORM, "P3_HARMFUL": DO_NOT,
           "NO_EFFECT": DO_NOT, "INTERVENTION_UNNECESSARY": DO_NOT}

# Indicator groups: what the supervisor may look at (all label-free, calibration only)
GROUPS = {
    "signal":     ["gain_global", "gain_spread", "n_bad_ch", "shift_smd", "corr_change",
                   "burst_ratio", "mmd_static"],
    "decoder":    ["conf_static", "entropy_static", "flip_static", "prev_entropy_static"],
    "renorm_cmp": ["agree", "d_conf", "d_entropy", "d_flip", "prev_entropy_renorm", "mmd_renorm"],
}
ALL_INDICATORS = [i for g in GROUPS.values() for i in g]


# ---------- data containers ----------
@dataclass(frozen=True)
class CalibInput:
    X: np.ndarray      # (n_windows, 56) features of the unlabelled calibration recording
    seg: np.ndarray    # (n_windows,) id of the contiguous recording each window came from
    rms: np.ndarray    # (n_segments, 28) raw RMS per recording

    def __post_init__(self):
        assert not any(f.name in ("y", "labels") for f in fields(self)), "labels in CalibInput"
        assert self.X.ndim == 2 and len(self.seg) == len(self.X)


@dataclass(frozen=True)
class EvalSet:
    X: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class FrozenDecoder:
    mu: np.ndarray     # day-1 feature mean
    sd: np.ndarray     # day-1 feature SD
    lda: LDA
    cols: np.ndarray   # feature columns used

    def proba(self, X, stats=None):
        mu, sd = stats if stats is not None else (self.mu, self.sd)
        return self.lda.predict_proba((X[:, self.cols] - mu) / sd)

    def predict(self, X, stats=None):
        return self.lda.classes_[self.proba(X, stats).argmax(1)]


@dataclass(frozen=True)
class DayOneRef:
    mu: np.ndarray; sd: np.ndarray        # feature stats (training day)
    corr: np.ndarray                      # inter-channel correlation of log MAV
    rms: np.ndarray                       # median raw RMS per channel
    burst: float                          # log(q99/q50) of window total MAV
    conf: float                           # static mean max posterior on day-1 trial 5 (unlabelled use)
    Zs: np.ndarray                        # standardised day-1 sample for MMD


def stats(X):
    """Per-feature mean/SD; zero SD -> 1 (StandardScaler convention)."""
    sd = X.std(0)
    return X.mean(0), np.where(sd > 0, sd, 1.0)


def fit_decoder(X1, y1, cols=None):
    cols = np.arange(X1.shape[1]) if cols is None else np.asarray(cols)
    mu, sd = stats(X1[:, cols])
    return FrozenDecoder(mu, sd, LDA().fit((X1[:, cols] - mu) / sd, y1), cols)


def log_corr(X):
    return np.corrcoef(np.log(X[:, :N_CH] + 1e-12).T)


def burst(X):
    tot = X[:, :N_CH].sum(1)
    return float(np.log(np.percentile(tot, 99) / np.percentile(tot, 50)))


def make_ref(X1, rms1, dec, X_trial5, rng, mmd_n):
    mu, sd = stats(X1)
    idx = rng.choice(len(X1), min(mmd_n, len(X1)), replace=False)
    conf = float(dec.proba(X_trial5).max(1).mean())
    return DayOneRef(mu, sd, log_corr(X1), np.median(rms1, 0), burst(X1), conf, (X1[idx] - mu) / sd)


# ---------- perturbations (applied to raw EMG) ----------
def draw_perturbation(cond, rng, ref_rms):
    """One random draw; the same draw is used for calibration and evaluation of a case."""
    t = cond["type"]
    if t == "gain_channel":
        ch = rng.choice(N_CH, cond["n_channels"], replace=False)
        return {"ch": ch, "g": 10 ** rng.uniform(-cond["log10_range"], cond["log10_range"], len(ch))}
    if t in ("dead_channel", "noise"):
        return {"ch": rng.choice(N_CH, cond["n_channels"], replace=False), "ref_rms": ref_rms}
    if t == "transient":
        return {"ref_rms": ref_rms}
    return {}


def apply_raw(raw, cond, draw, phase, rng, rings, fs):
    """phase: 'calib' or 'eval'. Transients hit calibration only."""
    t, x = cond["type"], raw.copy()
    if t == "gain_global":
        x *= cond["factor"]
    elif t == "gain_channel":
        x[:, draw["ch"]] *= draw["g"]
    elif t == "dead_channel":
        c = draw["ch"]
        x[:, c] = rng.standard_normal((len(x), len(c))) * cond["residual_rel"] * draw["ref_rms"][c]
    elif t == "noise":
        c = draw["ch"]
        x[:, c] += rng.standard_normal((len(x), len(c))) * cond["noise_rel"] * draw["ref_rms"][c]
    elif t == "rotation":
        for r in rings:
            x[:, r] = raw[:, np.roll(r, cond["shift"])]
    elif t == "transient" and phase == "calib":
        n = int(cond["dur_s"] * fs)
        s = rng.integers(0, len(x) - n)
        tt = np.arange(n) / fs
        x[s:s + n] += cond["amp_rel"] * draw["ref_rms"] * np.sin(2 * np.pi * cond["freq_hz"] * tt)[:, None]
    return x


# ---------- label-free indicators ----------
def entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(-1) / np.log(K)


def flip_rate(pred, seg):
    same_seg = seg[1:] == seg[:-1]
    return float((pred[1:] != pred[:-1])[same_seg].mean())


def prev_entropy(pred, classes):
    h = np.array([(pred == c).mean() for c in classes])
    return float(entropy(h))


def mmd(A, B):
    """RBF MMD^2 with median-distance bandwidth (biased estimator, fine for ranking)."""
    Z = np.vstack([A, B])
    d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    k = np.exp(-d / np.median(d[d > 0]))
    n = len(A)
    return float(k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean())


def bad_channels(calib, ref, log10_th):
    """Channels whose RMS ratio deviates > log10_th decades from the median ratio (flat or hot)."""
    lr = np.log10(np.median(calib.rms, 0) / ref.rms)
    return np.where(np.abs(lr - np.median(lr)) > log10_th)[0]


def indicators(calib, ref, dec, cfg, rng):
    assert isinstance(calib, CalibInput) and isinstance(ref, DayOneRef)
    X, seg = calib.X, calib.seg
    lr = np.log(np.median(calib.rms, 0) / ref.rms)
    rn = stats(X)                                   # renorm statistics = calibration only
    P0, P1 = dec.proba(X), dec.proba(X, rn)
    p0, p1 = dec.lda.classes_[P0.argmax(1)], dec.lda.classes_[P1.argmax(1)]
    idx = rng.choice(len(X), min(cfg["indicators"]["mmd_n"], len(X)), replace=False)
    ind = {
        "gain_global": abs(float(np.median(lr))),
        "gain_spread": float(1.4826 * np.median(np.abs(lr - np.median(lr)))),
        "n_bad_ch": len(bad_channels(calib, ref, cfg["indicators"]["bad_channel_log10"])),
        "shift_smd": float(np.log1p(np.mean(np.abs(X.mean(0) - ref.mu) / ref.sd))),
        "corr_change": float(np.linalg.norm(np.nan_to_num(log_corr(X)) - ref.corr) / N_CH),
        "burst_ratio": burst(X) - ref.burst,
        "mmd_static": mmd(ref.Zs, (X[idx] - ref.mu) / ref.sd),
        "conf_static": float(P0.max(1).mean()),
        "entropy_static": float(entropy(P0).mean()),
        "flip_static": flip_rate(p0, seg),
        "prev_entropy_static": prev_entropy(p0, dec.lda.classes_),
        "agree": float((p0 == p1).mean()),
        "d_conf": float(P1.max(1).mean() - P0.max(1).mean()),
        "d_entropy": float(entropy(P1).mean() - entropy(P0).mean()),
        "d_flip": flip_rate(p1, seg) - flip_rate(p0, seg),
        "prev_entropy_renorm": prev_entropy(p1, dec.lda.classes_),
        "mmd_renorm": mmd(ref.Zs, (X[idx] - rn[0]) / rn[1]),
    }
    return ind


# ---------- optional stage 2 for P1: label-free ring re-map + drop bad channels ----------
def remap_perm(calib, ref, rings, ring_groups, max_shift, min_rel, bad):
    """Pick a circular ring shift per electrode group that best matches the day-1 RMS profile.
    Flagged (bad) calibration channels are left out of the match."""
    lc = np.log(np.median(calib.rms, 0))
    lref = np.log(ref.rms)
    perm = np.arange(N_CH)
    for grp in ring_groups:
        chans = np.concatenate([rings[i] for i in grp])

        def score(k):
            p = perm.copy()
            for i in grp:
                p[rings[i]] = np.roll(rings[i], k)
            ok = ~np.isin(p[chans], bad)
            a, b = lc[p[chans]][ok], lref[chans][ok]
            return float((((a - a.mean()) - (b - b.mean())) ** 2).sum()), p

        s0, _ = score(0)
        sk, pk = min((score(k) for k in range(-max_shift, max_shift + 1)), key=lambda z: z[0])
        if sk < (1 - min_rel) * s0:
            perm = pk
    return perm


def stage2_bacc(calib, ref, X1, y1, ev, cfg):
    """Re-map rings + drop flagged channels (decoder refit on day-1 labels only) + renorm."""
    lb = cfg["indicators"]["bad_channel_log10"]
    perm = remap_perm(calib, ref, cfg["rings"], cfg["ring_groups"], cfg["stage2"]["max_shift"],
                      cfg["stage2"]["min_rel_improvement"], bad_channels(calib, ref, lb))
    pc = np.concatenate([perm, N_CH + perm])
    Xc = calib.X[:, pc]
    bad = bad_channels(CalibInput(Xc, calib.seg, calib.rms[:, perm]), ref, lb)
    keep = np.array([c for c in range(N_CH) if c not in set(bad)])
    cols = np.concatenate([keep, N_CH + keep])
    dec2 = fit_decoder(X1, y1, cols)
    pred = dec2.predict(ev.X[:, pc], stats(Xc[:, cols]))
    return balanced_accuracy_score(ev.y, pred), int((perm != np.arange(N_CH)).any()), len(bad)


# ---------- ground truth (labels used here only) ----------
def score_case(dec, calib, ev):
    static = balanced_accuracy_score(ev.y, dec.predict(ev.X))
    renorm = balanced_accuracy_score(ev.y, dec.predict(ev.X, stats(calib.X)))
    return static, renorm


def true_outcome(static, renorm, day1, th):
    d, acc = renorm - static, day1 - th["acceptable_margin"]
    if d < th["harm_delta"]:
        return "P3_HARMFUL"
    if d > th["benefit_delta"]:
        return "RESTORES" if renorm >= acc else "P1_INSUFFICIENT"
    return "INTERVENTION_UNNECESSARY" if static >= acc else "NO_EFFECT"


# ---------- supervisor model and decisions ----------
class _Const:
    def __init__(self, p): self.p = p
    def predict_proba(self, X): return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def fit_prob(X, t, C):
    """Logistic regression on standardised indicators; constant if dev has one class only."""
    if len(np.unique(t)) < 2:
        return _Const(float(np.mean(t)))
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced",
                                                              max_iter=2000)).fit(X, t)


def decide(p_harm, p_gain, thr, band):
    hi, lo = thr + band, thr - band
    if p_harm >= hi:
        return DO_NOT
    if p_gain >= hi and p_harm <= lo:
        return RENORM
    if p_gain <= lo and p_harm <= lo:
        return DO_NOT          # nothing to gain, nothing to fear
    return ABSTAIN


def conventional(ind, ref_conf, conf_drop):
    """Signal quality OK and confidence dropped -> renormalise."""
    return RENORM if ind["n_bad_ch"] == 0 and ind["conf_static"] < ref_conf - conf_drop else DO_NOT


def auc(t, s):
    t = np.asarray(t)
    return float(roc_auc_score(t, s)) if 0 < t.sum() < len(t) else np.nan
