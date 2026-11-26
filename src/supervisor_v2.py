"""v2 supervisor (PROPOSAL, not approved): calibration trust -> diagnosis -> candidate fix -> probe check.

Builds on src/supervisor.py (v1, unchanged). Information rules:
  - label-free:  calibration windows, segment ids, raw RMS, day-1 reference stats, frozen decoder;
                 the system's OWN prompt sequence (which gesture it asked for, not what was done).
  - prompted probe: k prompted gestures from a separate trial; its labels are the prompts.
  - evaluation labels: later trials, used only by the scoring code in the main script.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import beta
from src import supervisor as v1

N_CH = v1.N_CH
SLOTS = ["static", "renorm", "renorm_drop", "renorm_remap", "renorm_drop_remap"]  # least -> most disruptive


@dataclass(frozen=True)
class DayOneRef2:
    """Extra day-1 statistics for diagnosis (from the labelled training day only)."""
    nb_corr: np.ndarray      # (28,) best log-MAV correlation with the two ring neighbours
    wl_mav: np.ndarray       # (28,) mean WL/MAV ratio (high-frequency content)
    corr: np.ndarray         # (28,28) log-MAV correlation matrix
    seg_burst_thr: float     # per-segment burst threshold (day-1 99th pct x factor)


def neighbours(rings):
    nb = {}
    for r in rings:
        for i, c in enumerate(r):
            nb[c] = [r[i - 1], r[(i + 1) % len(r)]]
    return nb


def nb_corr(X, rings):
    C = np.nan_to_num(v1.log_corr(X))
    return np.array([C[c, n].max() for c, n in sorted(neighbours(rings).items())])


def wl_mav(X):
    return (X[:, N_CH:] / np.maximum(X[:, :N_CH], 1e-12)).mean(0)


def seg_burst(Xs):
    tot = Xs[:, :N_CH].sum(1)
    return float(tot.max() / np.median(tot))


def make_ref2(X1, seg1, cfg):
    b = [seg_burst(X1[seg1 == s]) for s in np.unique(seg1)]
    thr = float(np.percentile(b, 99) * cfg["segment_checks"]["burst_factor"])
    return DayOneRef2(nb_corr(X1, cfg["rings"]), wl_mav(X1), np.nan_to_num(v1.log_corr(X1)), thr)


# ---------- perturbations: v1 ones + cuff rotation limited to chosen ring groups ----------
def apply_raw(raw, cond, draw, phase, rng, cfg):
    if cond["type"] == "rotation":
        x = raw.copy()
        for g in cond["groups"]:
            for i in cfg["ring_groups"][g]:
                r = cfg["rings"][i]
                x[:, r] = raw[:, np.roll(r, cond["shift"])]
        return x
    if cond["type"] == "weak_channel":
        x = raw.copy()
        x[:, draw["ch"]] *= 10 ** (-cond["log10_drop"])
        return x
    return v1.apply_raw(raw, cond, draw, phase, rng, cfg["rings"], cfg["fs"])


def draw_perturbation(cond, rng, ref_rms):
    if cond["type"] == "weak_channel":
        return {"ch": rng.choice(N_CH, cond["n_channels"], replace=False)}
    return v1.draw_perturbation(cond, rng, ref_rms)


# ---------- step 1: segment checks (localise bad calibration segments for a targeted repeat) ----------
def segment_flags(calib, prompts, rest, ref2, cfg):
    """Returns {segment index: reason}. Uses the prompt sequence, never what was performed."""
    sc = cfg["segment_checks"]
    act = np.array([np.median(calib.X[calib.seg == s, :N_CH].sum(1)) for s in range(len(prompts))])
    rest_act = act[[i for i, p in enumerate(prompts) if p == rest]].mean()
    flags = {}
    for s, p in enumerate(prompts):
        if seg_burst(calib.X[calib.seg == s]) > ref2.seg_burst_thr:
            flags[s] = "transient"
        elif p != rest and act[s] < sc["inactive_ratio"] * rest_act:
            flags[s] = "inactive"
    return flags


# ---------- step 2: calibration-quality features (v1 indicators reused) ----------
def quality_features(ind, flags):
    return {**ind, "n_inactive": sum(r == "inactive" for r in flags.values()),
            "n_transient_seg": sum(r == "transient" for r in flags.values())}


# ---------- step 3: diagnosis (evidence only, no action) ----------
def channel_diagnosis(calib, ref, ref2, cfg):
    """Per channel: 'confirmed' (all evidence), 'suspected' (some), or absent. Evidence:
    E1 amplitude off the across-channel median ratio, E2 persistence over segments,
    E3 loss of correlation with both ring neighbours, E4 high-frequency (WL/MAV) rise = noise."""
    d = cfg["channel_diagnosis"]
    seg_ids = np.unique(calib.seg)
    lr = np.log10(calib.rms / ref.rms)                         # (n_seg, 28)
    dev = lr - np.median(lr, 1, keepdims=True)
    e1 = np.abs(np.median(dev, 0)) >= d["amp_decades_confirm"]
    e1_weak = np.abs(np.median(dev, 0)) >= d["amp_decades_suspect"]
    hf = np.log(np.array([wl_mav(calib.X[calib.seg == s]) for s in seg_ids]) / ref2.wl_mav)
    hf_dev = hf - np.median(hf, 1, keepdims=True)
    e4 = np.median(hf_dev, 0) >= np.log(d["wl_mav_ratio_confirm"])
    persist = np.maximum((np.abs(dev) >= d["amp_decades_suspect"]).mean(0),
                         (hf_dev >= np.log(d["wl_mav_ratio_confirm"])).mean(0))
    e2 = persist >= d["persistence"]
    e3 = nb_corr(calib.X, cfg["rings"]) < d["nb_corr_ratio"] * ref2.nb_corr
    status = {}
    for c in range(N_CH):
        if (e1[c] or e4[c]) and e2[c] and e3[c]:
            status[c] = "confirmed"
        elif e1_weak[c] or e4[c] or e3[c]:
            status[c] = "suspected"
    return status


def ring_shift_scores(lc, lref, rings, grp, bad, max_shift):
    """SSE between centred log-RMS ring profiles for each circular shift, per ring."""
    out = []
    for i in grp:
        r = np.array(rings[i])
        s = {}
        for k in range(-max_shift, max_shift + 1):
            src = np.roll(r, k)
            ok = ~np.isin(src, bad) & ~np.isin(r, bad)
            a, b = lc[src][ok], lref[r][ok]
            s[k] = float((((a - a.mean()) - (b - b.mean())) ** 2).sum())
        out.append(s)
    return out


def perm_for(rings, groups_k, ring_groups):
    p = np.arange(N_CH)
    for g, k in groups_k.items():
        for i in ring_groups[g]:
            p[rings[i]] = np.roll(rings[i], k)
    return p


def rotation_diagnosis(calib, ref, ref2, bad, cfg):
    """Per ring group: ('confirmed'|'suspected', k) or absent. Confirmed needs: best shift != 0 in
    every ring of the group, the same shift in all of them, SSE margin, and a corroborating
    improvement of the inter-channel correlation structure."""
    d = cfg["rotation_diagnosis"]
    lc, lref = np.log(np.median(calib.rms, 0)), np.log(ref.rms)
    C = np.nan_to_num(v1.log_corr(calib.X))
    out = {}
    for g, grp in enumerate(cfg["ring_groups"]):
        scores = ring_shift_scores(lc, lref, cfg["rings"], grp, bad, d["max_shift"])
        best = [min(s, key=s.get) for s in scores]
        margin = [1 - s[k] / s[0] if s[0] > 0 else 0.0 for s, k in zip(scores, best)]
        if all(k == 0 for k in best):
            continue
        k = max(set(best), key=best.count)
        chans = np.concatenate([cfg["rings"][i] for i in grp])
        p = perm_for(cfg["rings"], {g: k}, cfg["ring_groups"])
        c0 = np.linalg.norm(C[np.ix_(chans, chans)] - ref2.corr[np.ix_(chans, chans)])
        ck = np.linalg.norm(C[np.ix_(p[chans], p[chans])] - ref2.corr[np.ix_(chans, chans)])
        corr_gain = 1 - ck / c0 if c0 > 0 else 0.0
        if (len(set(best)) == 1 and min(margin) >= d["sse_margin_confirm"]
                and corr_gain >= d["corr_gain_confirm"]):
            out[g] = ("confirmed", k)
        elif max(margin) >= d["sse_margin_suspect"]:
            out[g] = ("suspected", k)
    return out


# ---------- step 4: candidate corrections ----------
def candidates(chan, rot, cfg):
    """Slot -> (perm, dropped channels, evidence level). Only diagnosed fixes become candidates.
    Drop candidate = confirmed channels if any (level confirmed), else suspected ones (ambiguous)."""
    conf = sorted(c for c, s in chan.items() if s == "confirmed")
    drop, drop_lvl = (conf, "confirmed") if conf else (sorted(chan), "suspected")
    rot_lvl = "confirmed" if rot and all(v[0] == "confirmed" for v in rot.values()) else "suspected"
    perm = perm_for(cfg["rings"], {g: v[1] for g, v in rot.items()}, cfg["ring_groups"])
    ident = np.arange(N_CH)
    c = {"static": (ident, [], "none"), "renorm": (ident, [], "none")}
    if drop:
        c["renorm_drop"] = (ident, drop, drop_lvl)
    if rot:
        c["renorm_remap"] = (perm, [], rot_lvl)
    if drop and rot:
        both = "confirmed" if drop_lvl == rot_lvl == "confirmed" else "suspected"
        c["renorm_drop_remap"] = (perm, drop, both)
    return c


def predictor(slot, cand, calib, X1, y1, dec):
    """Returns f(X) -> predictions. Drops refit the decoder on day-1 labels only."""
    perm, drop, _ = cand
    if slot == "static":
        return dec.predict
    pc = np.concatenate([perm, N_CH + perm])
    keep = np.array([c for c in range(N_CH) if c not in set(drop)])
    cols = np.concatenate([keep, N_CH + keep])
    d = dec if not drop else v1.fit_decoder(X1, y1, cols)
    st = v1.stats(calib.X[:, pc][:, cols])
    return lambda X: d.predict(X[:, pc], st)


# ---------- step 5: probe-based commit / rollback ----------
def select(probe, per_gesture, levels, quality_pass, cfg):
    """Least disruptive candidate whose probe evidence justifies it. Returns (slot, reason)."""
    v = cfg["verification"]

    def better(a, b, need, min_g):
        n_ok = int((per_gesture[a] >= per_gesture[b]).sum())
        return probe[a] - probe[b] >= need and n_ok >= min_g

    if quality_pass:
        chosen, reason = "renorm", "default"
        if probe["renorm"] - probe["static"] <= -v["rollback_delta"]:
            chosen, reason = "static", "rollback: renorm worse on probe"
    else:
        chosen, reason = "static", "calibration untrusted"
        if better("renorm", "static", v["commit_delta_ambiguous"], v["min_gestures_better"]):
            chosen, reason = "renorm", "untrusted calibration but probe clearly better"
    for slot in SLOTS[2:]:
        if slot not in probe:
            continue
        if levels[slot] == "confirmed":
            ok = probe[slot] - probe[chosen] >= -v["noninferior_delta"]
        else:
            ok = better(slot, chosen, v["commit_delta_ambiguous"], v["min_gestures_better"])
        if ok:
            chosen, reason = slot, f"{slot} ({levels[slot]})"
    return chosen, reason


def select_auto(levels, quality_pass):
    """No probe: only confirmed diagnoses act; untrusted calibration -> keep static."""
    if not quality_pass:
        return "static", "calibration untrusted"
    d = levels.get("renorm_drop") == "confirmed"
    m = levels.get("renorm_remap") == "confirmed"
    slot = {(0, 0): "renorm", (1, 0): "renorm_drop", (0, 1): "renorm_remap", (1, 1): "renorm_drop_remap"}[(d, m)]
    return slot, "default" if slot == "renorm" else f"{slot} (confirmed)"


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)
