"""07 - v2 supervisor: is the calibration trustworthy, what failed, which least-disruptive fix, did it work?

STATUS: PROPOSAL, NOT APPROVED. Do not run on real data before Ella approves configs/supervisor_v2.json
and commits it. Design and rationale: DESIGN_v2.md.

Run from the repo root:  python scripts\\07_supervisor_v2.py [--config configs\\supervisor_v2.json] [--final]

Per case (participant x base x condition x repeat):
  calibration trial  = 17 prompted gestures, labels NOT used (only the prompt order is known)
  probe trial        = 4 prompted gestures from a different trial; prompt = label (system knowledge)
  evaluation trials  = later trials; labels used only for scoring after every decision is stored
Flow: segment checks -> targeted repeat -> calibration-quality model -> channel / rotation diagnosis
      -> candidate fixes -> probe commit / rollback -> escalate if still below day-1 level.
Learned part (calibration-quality model, v1 comparison model) is fitted on participants_fit only and
evaluated on participants_eval. final_test_participants are refused unless --final on a clean tree.
Outputs: results/07_supervisor_v2/<timestamp>/ cases.csv, summary.md, burden_vs_loss.png,
         config_used.json, run_info.json
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score as bacc

sys.path.insert(0, ".")
from src.grabmyo import load_trial, windows, features  # noqa: E402
from src import supervisor as v1  # noqa: E402
from src import supervisor_v2 as v2  # noqa: E402

DETERMINISTIC = {"none", "gain_global", "rotation"}
RAW_FREE = {"none", "wrong_gesture", "rest_instead"}       # raw signal untouched
GESTURES = list(range(1, v1.K + 1))
VERSIONS = ["init", "rep"]                                  # before / after targeted repeat


# ---------------- data ----------------
def trial_record(raw):
    return features(windows(raw)), np.sqrt((raw ** 2).mean(0))


def load_participant(p, cfg):
    tr = cfg["train"]
    X1, y1, seg1, rms1 = [], [], [], []
    for g in GESTURES:
        for t in tr["trials"]:
            f, r = trial_record(load_trial(tr["session"], p, g, t, root=cfg["data_root"]))
            seg1 += [len(rms1)] * len(f); X1.append(f); y1 += [g] * len(f); rms1.append(r)
    bases = {}
    for b, spec in cfg["bases"].items():
        need_raw = any(cfg["conditions"][c]["type"] not in RAW_FREE for c in cfg["design"][b])
        cache = {}
        for g in GESTURES:
            for t in [spec["calib_trial"], spec["probe_trial"]] + spec["eval_trials"]:
                raw = load_trial(spec["session"], p, g, t, root=cfg["data_root"])
                f, r = trial_record(raw)
                cache[(g, t)] = {"f": f, "rms": r, "raw": raw.astype(np.float32) if need_raw else None}
        bases[b] = cache
    return np.vstack(X1), np.array(y1), np.array(seg1), np.array(rms1), bases


def get_trial(cache, g, t, cond, draw, phase, rng, cfg):
    rec = cache[(g, t)]
    if cond["type"] in RAW_FREE or (cond["type"] == "transient" and phase != "calib"):
        return rec["f"], rec["rms"]
    raw = v2.apply_raw(rec["raw"].astype(np.float64), cond, draw, phase, rng, cfg)
    return trial_record(raw)


def performed_gestures(cond, rng, rest):
    """What the simulated user actually does for each of the 17 prompts."""
    done = list(GESTURES)
    active = [g for g in GESTURES if g != rest]
    if cond["type"] in ("wrong_gesture", "rest_instead"):
        for i in rng.choice(len(active), cond["n_prompts"], replace=False):
            g = active[i]
            done[g - 1] = rest if cond["type"] == "rest_instead" else int(rng.choice([a for a in active if a != g]))
    return done


def build_calib(cache, spec, cond, draw, done, hits, rng, cfg):
    none = cfg["conditions"]["none"]
    Xc, seg, rms = [], [], []
    for i, g in enumerate(done):
        c = none if (cond["type"] == "transient" and i not in hits) else cond
        f, r = get_trial(cache, g, spec["calib_trial"], c, draw, "calib", rng, cfg)
        Xc.append(f); seg += [i] * len(f); rms.append(r)
    return v1.CalibInput(np.vstack(Xc), np.array(seg), np.array(rms))


def labelled(cache, gestures, trials, cond, draw, rng, cfg, phase):
    X, y = [], []
    for g in gestures:
        for t in trials:
            f, _ = get_trial(cache, g, t, cond, draw, phase, rng, cfg)
            X.append(f); y += [g] * len(f)
    return np.vstack(X), np.array(y)


# ---------------- one case ----------------
def run_case(p, b, cname, rep, cache, dec, ref, ref2, X1, y1, cfg):
    cond, spec = cfg["conditions"][cname], cfg["bases"][b]
    key = [cfg["seed"], p, list(cfg["bases"]).index(b), list(cfg["conditions"]).index(cname), rep]
    rng = np.random.default_rng(key)
    rest = cfg["rest_gesture"]
    draw = v2.draw_perturbation(cond, rng, ref.rms)
    done = performed_gestures(cond, rng, rest)
    n_hit = max(1, round(cond.get("frac_segments", 0) * len(GESTURES)))
    hits = set(rng.choice(len(GESTURES), n_hit, replace=False)) if cond["type"] == "transient" else set()
    calib = {"init": build_calib(cache, spec, cond, draw, done, hits, rng, cfg)}

    # ---- label-free side: segment checks, targeted repeat, indicators, diagnosis, candidates ----
    flags = v2.segment_flags(calib["init"], GESTURES, rest, ref2, cfg)
    flags = flags if len(flags) <= cfg["segment_checks"]["max_repeat"] else {}
    done_rep = [GESTURES[i] if i in flags else g for i, g in enumerate(done)]
    calib["rep"] = build_calib(cache, spec, cond, draw, done_rep, hits - set(flags), rng, cfg) if flags else calib["init"]
    row = {"participant": p, "base": b, "condition": cname, "rep": rep,
           "bad_by_construction": cname in cfg["bad_calibration_conditions"],
           "n_flagged": len(flags), "flag_reasons": ";".join(sorted(set(flags.values())))}
    cands = {}
    for ver in VERSIONS:
        ind = v1.indicators(calib[ver], ref, dec, cfg, np.random.default_rng(key + [1]))
        fl = flags if ver == "init" else v2.segment_flags(calib[ver], GESTURES, rest, ref2, cfg)
        q = v2.quality_features(ind, fl)
        row.update(q if ver == "init" else {f"rep_{k}": v for k, v in q.items()})
        chan = v2.channel_diagnosis(calib[ver], ref, ref2, cfg)
        rot = v2.rotation_diagnosis(calib[ver], ref, ref2, sorted(chan), cfg)
        cands[ver] = v2.candidates(chan, rot, cfg)
        row[f"{ver}_ch_confirmed"] = " ".join(str(c) for c, s in sorted(chan.items()) if s == "confirmed")
        row[f"{ver}_ch_suspected"] = " ".join(str(c) for c, s in sorted(chan.items()) if s == "suspected")
        row[f"{ver}_rotation"] = " ".join(f"g{g}:{s}:{k}" for g, (s, k) in rot.items())
        for slot in v2.SLOTS:
            row[f"lvl_{ver}_{slot}"] = cands[ver][slot][2] if slot in cands[ver] else ""
    preds = {ver: {s: v2.predictor(s, c, calib[ver], X1, y1, dec) for s, c in cands[ver].items()} for ver in VERSIONS}

    # ---- prompted probe (separate trial; prompt = label) ----
    pg = cfg["verification"]["probe_gestures"]
    Xp, yp = labelled(cache, pg, [spec["probe_trial"]], cond, draw, rng, cfg, "probe")
    for ver in VERSIONS:
        probe, per_g = {}, {}
        for s, f in preds[ver].items():
            ok = f(Xp) == yp
            probe[s], per_g[s] = float(ok.mean()), np.array([ok[yp == g].mean() for g in pg])
            row[f"probe_{ver}_{s}"] = probe[s]
        levels = {s: cands[ver][s][2] for s in cands[ver]}
        for qp in (True, False):
            row[f"sel_probe_{ver}_{qp}"], row[f"why_probe_{ver}_{qp}"] = v2.select(probe, per_g, levels, qp, cfg)
            row[f"sel_auto_{ver}_{qp}"], row[f"why_auto_{ver}_{qp}"] = v2.select_auto(levels, qp)

    # ---- evaluation labels: scoring only, after all decisions above are stored ----
    Xe, ye = labelled(cache, GESTURES, spec["eval_trials"], cond, draw, rng, cfg, "eval")
    for ver in VERSIONS:
        for s, f in preds[ver].items():
            row[f"eval_{ver}_{s}"] = bacc(ye, f(Xe))
    mu, sd = v1.stats(calib["init"].X)
    recal = LDA().fit((calib["init"].X - mu) / sd, np.repeat(GESTURES, np.bincount(calib["init"].seg)))
    row["eval_recal"] = bacc(ye, recal.predict((Xe - mu) / sd))
    row["ev_static"], row["ev_renorm"] = row["eval_init_static"], row["eval_init_renorm"]
    row["true_fail_ch"] = " ".join(map(str, sorted(draw["ch"]))) if cname in cfg["channel_failure_conditions"] else ""
    row["true_weak_ch"] = " ".join(map(str, sorted(draw["ch"]))) if cond["type"] == "weak_channel" else ""
    row["true_rot_k"] = -cond["shift"] if cond["type"] == "rotation" else 0
    return row


def build_all_cases(cfg, participants):
    rows = []
    for p in participants:
        t0 = time.time()
        X1, y1, seg1, rms1, bases = load_participant(p, cfg)
        dec = v1.fit_decoder(X1, y1)
        s1 = cfg["bases"]["s1"]
        f5 = np.vstack([bases["s1"][(g, s1["calib_trial"])]["f"] for g in GESTURES])
        ref = v1.make_ref(X1, rms1, dec, f5, np.random.default_rng([cfg["seed"], p]), cfg["indicators"]["mmd_n"])
        ref2 = v2.make_ref2(X1, seg1, cfg)
        none, rng0 = cfg["conditions"]["none"], np.random.default_rng(0)
        Xe, ye = labelled(bases["s1"], GESTURES, s1["eval_trials"], none, {}, rng0, cfg, "eval")
        Xp, yp = labelled(bases["s1"], cfg["verification"]["probe_gestures"], [s1["probe_trial"]], none, {}, rng0, cfg, "probe")
        day1, day1_probe = bacc(ye, dec.predict(Xe)), float((dec.predict(Xp) == yp).mean())
        for b, conds in cfg["design"].items():
            for cname in conds:
                for rep in range(1 if cname in DETERMINISTIC else cfg["n_reps_random"]):
                    row = run_case(p, b, cname, rep, bases[b], dec, ref, ref2, X1, y1, cfg)
                    rows.append({**row, "day1_ref": day1, "day1_probe": day1_probe})
        print(f"P{p}: {sum(r['participant'] == p for r in rows)} cases, day1 {day1:.2f}, {time.time() - t0:.0f}s")
        del bases
    return pd.DataFrame(rows)


# ---------------- learned parts: fit on fit participants, predict on report participants ----------------
def splits(cfg):
    fit, ev = cfg["participants_fit"], cfg["participants_eval"]
    if ev:
        return [(fit, ev)], ev
    return [([q for q in fit if q != p], [p]) for p in fit], fit


def fit_predict(df, cols, target, folds, C, cols_test=None):
    out = np.full(len(df), np.nan)
    for dev, test in folds:
        assert not set(dev) & set(test), "fit/eval participant overlap"
        D, T = df.participant.isin(dev).values, df.participant.isin(test).values
        m = v1.fit_prob(df.loc[D, cols].values, target[D], C)
        out[T] = m.predict_proba(df.loc[T, cols_test or cols].values)[:, 1]
    return out


def learned(df, cfg):
    folds, report = splits(cfg)
    q, th = cfg["quality"], cfg["thresholds"]
    bad = df.bad_by_construction.values
    harm = (df.ev_renorm - df.ev_static < th["harm_delta"]).values
    sets = {**{f: [f] for f in q["features"]}, "joint3": q["features"],
            "joint3+segment": q["features"] + q["extra_features"],
            **{f"joint3-minus-{f}": [g for g in q["features"] if g != f] for f in q["features"]}}
    qp = {}
    for name, cols in sets.items():
        qp[(name, "bad")] = fit_predict(df, cols, bad, folds, q["C"])
        qp[(name, "harm")] = fit_predict(df, cols, harm, folds, q["C"])
    df["p_bad_init"] = qp[("joint3", "bad")]
    df["p_bad_rep"] = fit_predict(df, q["features"], bad, folds, q["C"], [f"rep_{f}" for f in q["features"]])
    s = cfg["v1_supervisor"]
    ph = fit_predict(df, v1.ALL_INDICATORS, harm, folds, s["C"])
    pgn = fit_predict(df, v1.ALL_INDICATORS, (df.ev_renorm - df.ev_static > th["benefit_delta"]).values, folds, s["C"])
    df["dec_v1"] = [v1.decide(h, g, s["p_threshold"], s["abstain_band"]) if np.isfinite(h) else ""
                    for h, g in zip(ph, pgn)]
    return df[df.participant.isin(report)].reset_index(drop=True), {k: v[df.participant.isin(report).values] for k, v in qp.items()}


# ---------------- policies ----------------
def apply_policies(df, cfg):
    sec, n_r = cfg["burden"]["trial_seconds"], cfg["burden"]["routine_prompts"]
    n_probe = len(cfg["verification"]["probe_gestures"])
    thr = cfg["quality"]["p_bad_threshold"]
    pass_i, pass_r = df.p_bad_init < thr, df.p_bad_rep < thr
    pick = lambda ver, kind, ok: [r[f"sel_{kind}_{ver}_{o}"] for (_, r), o in zip(df.iterrows(), ok)]
    pol = {
        "static": ("init", ["static"] * len(df), 0, 0),
        "always_renorm": ("init", ["renorm"] * len(df), n_r, 0),
        "v1_supervisor": ("init", ["renorm" if d == v1.RENORM else "static" for d in df.dec_v1], n_r, 0),
        "v2_auto": ("init", pick("init", "auto", pass_i), n_r, 0),
        "v2_repeat": ("rep", pick("rep", "auto", pass_r), n_r, df.n_flagged.values),
        "v2_verified": ("rep", pick("rep", "probe", pass_r), n_r + n_probe, df.n_flagged.values),
    }
    slot_cols = [f"eval_{v}_{s}" for v in VERSIONS for s in v2.SLOTS if f"eval_{v}_{s}" in df]
    df["eval_oracle"] = df[slot_cols].max(axis=1)
    for name, (ver, slots, n_g, n_rep) in pol.items():
        df[f"slot_{name}"] = slots
        df[f"eval_{name}"] = [r[f"eval_{ver}_{s}"] for (_, r), s in zip(df.iterrows(), slots)]
        df[f"gestures_{name}"] = n_g + np.asarray(n_rep) * (n_g > 0)
        df[f"seconds_{name}"] = df[f"gestures_{name}"] * sec
    df["slot_recal_prompted"], df["eval_recal_prompted"] = "recal", df.eval_recal
    df["gestures_recal_prompted"], df["seconds_recal_prompted"] = n_r, n_r * sec
    acc = df.day1_probe - cfg["verification"]["escalate_margin"]
    probe_chosen = [r[f"probe_rep_{s}"] for (_, r), s in zip(df.iterrows(), df.slot_v2_verified)]
    df["escalate_v2_verified"] = np.array(probe_chosen) < acc
    df["why_v2_verified"] = [r[f"why_probe_rep_{o}"] for (_, r), o in zip(df.iterrows(), pass_r)]
    return df, list(pol) + ["recal_prompted"]


# ---------------- reporting ----------------
def boot(df, fn, cfg):
    rng = np.random.default_rng(cfg["seed"] + 7)
    groups = [np.where(df.participant.values == p)[0] for p in df.participant.unique()]
    est, vals = fn(np.arange(len(df))), []
    for _ in range(cfg["n_bootstrap"]):
        vals.append(fn(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])))
    vals = np.array(vals, dtype=float)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5]) if np.isfinite(vals).any() else (np.nan, np.nan)
    return est, lo, hi


def ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def md(df):
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def chset(s):
    return set(map(int, s.split())) if isinstance(s, str) and s.strip() else set()


def summarise(df, qp, pols, cfg, info):
    c, th = cfg["criteria"], cfg["thresholds"]
    n_p = df.participant.nunique()
    L = [f"# 07 Supervisor v2 - {info['timestamp']} (stage {cfg['stage']})", "",
         f"Fit participants: {cfg['participants_fit']}. Reported participants: {sorted(df.participant.unique())} "
         f"(n = {n_p}, {len(df)} cases). Final-test participants locked: {not info['final']}.", ""]
    if n_p < cfg["min_participants_confirmatory"]:
        L += [f"**EXPLORATORY: n = {n_p} participants. Participant-bootstrap CIs are rough.**", ""]
    acc_lvl = df.day1_ref - th["acceptable_margin"]
    d = df.ev_renorm - df.ev_static
    H = []

    # 1 default renorm
    nat = df[(df.base != "s1") & (df.condition == "none")]
    dn = nat.ev_renorm - nat.ev_static
    k_h, n_n = int((dn < th["harm_delta"]).sum()), len(nat)
    ph = nat.assign(h=dn < th["harm_delta"]).groupby("participant").h.any()
    cp_case, cp_part = v2.clopper_pearson(k_h, n_n), v2.clopper_pearson(int(ph.sum()), len(ph))
    neg = df[(df.base == "s1") & (df.condition == "none")]
    k_neg = int((neg.ev_renorm - neg.ev_static < th["harm_delta"]).sum())
    L += ["## 1. Default renormalisation (natural re-donning cases only, s2/s3 'none')",
          f"- improved (d > {th['benefit_delta']}): {int((dn > th['benefit_delta']).sum())}/{n_n}; "
          f"harmful (d < {th['harm_delta']}): {k_h}/{n_n}, 95% CP CI of harm rate [{cp_case[0]:.3f}, {cp_case[1]:.3f}] "
          "(cases are clustered: 2 days per participant)",
          f"- participants with harm on any natural day: {int(ph.sum())}/{len(ph)}, CP CI [{cp_part[0]:.3f}, {cp_part[1]:.3f}]",
          f"- negative control (s1 none) renorm harmful: {k_neg}/{len(neg)} -> false-intervention risk if renorm is the default", ""]
    veto = []
    for cn, x in df.groupby("condition"):
        hx = (x.ev_renorm - x.ev_static) < th["harm_delta"]
        veto.append({"condition": cn, "n": len(x), "renorm_harmful": float(hx.mean()),
                     "v2_not_plain_renorm_when_harmful": float((x.slot_v2_verified[hx] != "renorm").mean()) if hx.any() else np.nan})
    L += ["Where renorm is harmful, and how often v2_verified chose something other than plain renorm:", md(pd.DataFrame(veto)), ""]
    H.append(("H1 default renorm is safe on natural re-donning", f"participant-level CP upper < {c['renorm_default_max_harm_upper']}; rejected if CP lower >= {c['renorm_default_reject_lower']}",
              f"{int(ph.sum())}/{len(ph)} [{cp_part[0]:.2f}, {cp_part[1]:.2f}]",
              "SUPPORTED" if cp_part[1] < c["renorm_default_max_harm_upper"]
              else ("REJECTED" if cp_part[0] >= c["renorm_default_reject_lower"] else "UNRESOLVED")))

    # 2 calibration quality
    bad = df.bad_by_construction.values
    harm = (d < th["harm_delta"]).values
    qrows = {}
    for (name, tgt), p in qp.items():
        t = bad if tgt == "bad" else harm
        qrows.setdefault(name, {"feature set": name})[f"AUC_{tgt}"] = ci(boot(df, lambda i: v1.auc(t[i], p[i]), cfg))
    L += ["## 2. Calibration-quality checks (held-out participants; target bad = by construction, harm = renorm d < -0.03)",
          md(pd.DataFrame(list(qrows.values()))), ""]
    j3 = qp[("joint3", "bad")]
    contrib = []
    for f in cfg["quality"]["features"]:
        pm = qp[(f"joint3-minus-{f}", "bad")]
        t = boot(df, lambda i: v1.auc(bad[i], j3[i]) - v1.auc(bad[i], pm[i]), cfg)
        contrib.append({"indicator": f, "AUC_loss_if_removed": ci(t), "contributes": "yes" if t[1] > 0 and t[0] >= c["contribution_min"] else "not shown"})
    L += ["Drop-one contribution within the joint model (bad calibration):", md(pd.DataFrame(contrib)), ""]
    qr = df.groupby(["base", "condition"], sort=False).agg(
        n=("participant", "size"), quality_fail=("p_bad_init", lambda x: float((x >= cfg["quality"]["p_bad_threshold"]).mean())),
        repeat_requested=("n_flagged", lambda x: float((x > 0).mean())),
        fail_after_repeat=("p_bad_rep", lambda x: float((x >= cfg["quality"]["p_bad_threshold"]).mean()))).reset_index()
    L += ["Quality verdict and targeted repeat by condition:", md(qr), ""]
    aj = boot(df, lambda i: v1.auc(bad[i], j3[i]), cfg)
    H.append(("H2 calibration quality is detectable on new participants", f"joint AUC >= {c['quality_auc_supported']} & CI low > {c['quality_ci_low']}",
              ci(aj), "SUPPORTED" if aj[0] >= c["quality_auc_supported"] and aj[1] > c["quality_ci_low"] else "UNRESOLVED"))

    # 3 channel diagnosis
    tp = fp = fn_ = 0
    benign_conf, weak_conf, rows = [], [], []
    for _, r in df.iterrows():
        T, C = chset(r.true_fail_ch), chset(r.rep_ch_confirmed)
        tp += len(T & C); fp += len(C - T); fn_ += len(T - C)
        if not T:
            benign_conf.append(bool(C))
        if r.true_weak_ch:
            weak_conf.append(len(chset(r.true_weak_ch) & C) / 3)
    prec = tp / (tp + fp) if tp + fp else np.nan
    sens = tp / (tp + fn_) if tp + fn_ else np.nan
    for (b, cn), x in df.groupby(["base", "condition"], sort=False):
        rows.append({"base": b, "condition": cn, "confirmed_ch": float(x.rep_ch_confirmed.map(lambda s: len(chset(s))).mean()),
                     "suspected_ch": float(x.rep_ch_suspected.map(lambda s: len(chset(s))).mean()),
                     "drop_committed": float(x.slot_v2_verified.str.contains("drop").mean()),
                     "rotation_confirmed": float(x.rep_rotation.str.contains("confirmed").mean()),
                     "remap_committed": float(x.slot_v2_verified.str.contains("remap").mean())})
    benign_rate = float(np.mean(benign_conf)) if benign_conf else np.nan
    L += ["## 3. Diagnosis vs intervention (after repeat; v2_verified commits)",
          f"Channel failure (dead/noise): channel-level sensitivity {sens:.2f}, precision {prec:.2f}; "
          f"cases without true failure with any confirmed channel: {benign_rate:.2f}; "
          f"weak (benign) channels confirmed as failed: {np.mean(weak_conf) if weak_conf else np.nan:.2f}", "",
          md(pd.DataFrame(rows)), ""]
    H.append(("H3 channel failure diagnosis is reliable", f"sens >= {c['channel_sensitivity_min']}, precision >= {c['channel_precision_min']}, benign false confirm <= {c['benign_false_confirm_max']}",
              f"{sens:.2f} / {prec:.2f} / {benign_rate:.2f}",
              "SUPPORTED" if sens >= c["channel_sensitivity_min"] and prec >= c["channel_precision_min"] and benign_rate <= c["benign_false_confirm_max"] else "REJECTED"))
    rot = df[df.condition == "rotation"]
    conf_any = df.rep_rotation.str.contains("confirmed")
    correct_k = rot.apply(lambda r: f"g0:confirmed:{r.true_rot_k}" in r.rep_rotation, axis=1)
    rot_prec = float(correct_k.sum() / conf_any.sum()) if conf_any.sum() else np.nan
    nat_remap = float(nat.slot_v2_verified.str.contains("remap").mean()) if len(nat) else np.nan
    nat_conf = float(nat.rep_rotation.str.contains("confirmed").mean()) if len(nat) else np.nan
    L += [f"Rotation: correct confirmed shift in {float(correct_k.mean()) if len(rot) else np.nan:.2f} of rotation cases; "
          f"precision of 'confirmed' over all cases {rot_prec:.2f}; natural s2/s3 cases: confirmed {nat_conf:.2f}, remap committed {nat_remap:.2f} "
          "(true rotation there is unknown: GRABMyo does not measure displacement).", ""]
    H.append(("H4 rotation diagnosis does not fire on natural re-donning", f"precision >= {c['rotation_precision_min']} & natural remap <= {c['natural_false_remap_max']}",
              f"{rot_prec:.2f} / {nat_remap:.2f}", "SUPPORTED" if rot_prec >= c["rotation_precision_min"] and nat_remap <= c["natural_false_remap_max"] else "REJECTED"))

    # 4 policies + burden
    prow = []
    for pol in pols:
        a = df[f"eval_{pol}"].values
        slot = df[f"slot_{pol}"].values
        acted = slot != "static"
        st, orc = df.ev_static.values, df.eval_oracle.values
        unnec_rep = (df.n_flagged > 0) & ~df.bad_by_construction if pol in ("v2_repeat", "v2_verified") else np.zeros(len(df), bool)
        esc = df.escalate_v2_verified.values if pol == "v2_verified" else np.zeros(len(df), bool)
        unwarr = esc & (a >= acc_lvl.values)
        prow.append({"policy": pol, "mean_bacc [CI]": ci(boot(df, lambda i: a[i].mean(), cfg)),
                     "residual_loss_vs_day1": float((df.day1_ref.values - a).mean()),
                     "harmful (< static-0.03)": float((a < st + th["harm_delta"]).mean()),
                     "unnecessary_intervention": float((acted & (st >= orc - th["regret_harmful"]) & (a <= st + th["benefit_delta"])).mean()),
                     "missed_intervention": float((~acted & (orc - st > th["benefit_delta"])).mean()),
                     "within_0.03_of_oracle": float((a >= orc - th["regret_harmful"]).mean()),
                     "seconds": float(df[f"seconds_{pol}"].mean()), "gestures": float(df[f"gestures_{pol}"].mean()),
                     "unnecessary_interruptions": float((unnec_rep | unwarr).mean()), "escalations": float(esc.mean())})
    P = pd.DataFrame(prow)
    L += ["## 4. Policies: accuracy, safety and user burden (oracle = best correction slot, upper bound)",
          md(P), f"Oracle mean bacc {df.eval_oracle.mean():.3f}. Seconds = {cfg['burden']['trial_seconds']} s per requested gesture "
          "(routine 17, targeted repeats, probe 4). Escalation (labelled recalibration request) is counted, not simulated.", ""]
    a_v, a_r, a_a = df.eval_v2_verified.values, df.eval_always_renorm.values, df.eval_v2_auto.values
    ni = boot(df, lambda i: a_v[i].mean() - a_r[i].mean(), cfg)
    hv, ha = (a_v < df.ev_static.values + th["harm_delta"]), (a_a < df.ev_static.values + th["harm_delta"])
    H.append(("H5 verification prevents harmful commits", f"v2_verified harmful <= {c['committed_harm_max']} and <= v2_auto",
              f"{hv.mean():.3f} vs {ha.mean():.3f}", "SUPPORTED" if hv.mean() <= c["committed_harm_max"] and hv.mean() <= ha.mean() else "REJECTED"))
    H.append(("H6 v2_verified non-inferior to always-renorm", f"diff CI low > -{c['noninferior_margin']}", ci(ni),
              "SUPPORTED" if ni[1] > -c["noninferior_margin"] else ("REJECTED" if ni[2] < -c["noninferior_margin"] else "UNRESOLVED")))
    pv = P.set_index("policy").loc["v2_verified"]
    extra = pv.seconds - P.set_index("policy").loc["always_renorm"].seconds
    H.append(("H7 burden acceptable", f"unnecessary interruptions <= {c['unnecessary_interruption_max']} & extra s <= {c['extra_seconds_max']}",
              f"{pv.unnecessary_interruptions:.2f} / {extra:.1f} s",
              "SUPPORTED" if pv.unnecessary_interruptions <= c["unnecessary_interruption_max"] and extra <= c["extra_seconds_max"] else "REJECTED"))

    # 5 per condition, v2_verified
    cr = []
    for (b, cn), x in df.groupby(["base", "condition"], sort=False):
        cr.append({"base": b, "condition": cn, "n": len(x), "static": x.ev_static.mean(), "renorm": x.ev_renorm.mean(),
                   "recal": x.eval_recal.mean(), "v2_verified": x.eval_v2_verified.mean(), "oracle": x.eval_oracle.mean(),
                   "chosen": ", ".join(f"{k}:{v}" for k, v in x.slot_v2_verified.value_counts().items()),
                   "escalated": float(x.escalate_v2_verified.mean())})
    L += ["## 5. Condition by condition (v2_verified)", md(pd.DataFrame(cr)), ""]

    # 6 recovery verification
    why = df.why_v2_verified
    rb = df[why.str.startswith("rollback")]
    rb_right = float((rb.ev_static >= rb.ev_renorm).mean()) if len(rb) else np.nan
    com = df[~df.slot_v2_verified.isin(["static", "renorm"])]
    com_harm = float((com.eval_v2_verified < com.ev_renorm + th["harm_delta"]).mean()) if len(com) else np.nan
    L += ["## 6. Recovery verification (probe = separate prompted trial, never the evaluation trials)",
          f"- rollbacks to static: {len(rb)}; right in hindsight (static >= renorm on eval): {rb_right:.2f}",
          f"- non-default fixes committed (drop/remap): {len(com)}; worse than plain renorm by > 0.03 on eval: {com_harm:.2f}",
          f"- escalations: {int(df.escalate_v2_verified.sum())}; warranted (final eval < day1 - {th['acceptable_margin']}): "
          f"{float((df.eval_v2_verified[df.escalate_v2_verified] < acc_lvl[df.escalate_v2_verified]).mean()) if df.escalate_v2_verified.any() else np.nan:.2f}",
          "- decision reasons: " + ", ".join(f"{k}: {v}" for k, v in why.value_counts().items()), ""]

    L += ["## 7. Hypotheses (criteria fixed in config before the run)",
          md(pd.DataFrame(H, columns=["hypothesis", "criterion", "estimate", "verdict"])), "",
          f"With n = {n_p} participants these verdicts are exploratory unless n >= {cfg['min_participants_confirmatory']} and stage = final."]
    return "\n".join(L), P


def figure(P, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in P.iterrows():
        ax.scatter(r.seconds, r.residual_loss_vs_day1)
        ax.annotate(r.policy, (r.seconds, r.residual_loss_vs_day1), fontsize=7)
    ax.set_xlabel("user interaction per session (s)")
    ax.set_ylabel("residual loss vs day 1 (bacc)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def git(*a):
    try:
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/supervisor_v2.json")
    ap.add_argument("--final", action="store_true", help="final evaluation on locked participants (once)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    participants = cfg["participants_fit"] + cfg["participants_eval"]
    locked = set(participants) & set(cfg["final_test_participants"])
    if locked and not args.final:
        sys.exit(f"STOP: final-test participants {sorted(locked)} in this run. Use --final only for the one final run.")
    if args.final and (git("status", "--porcelain") != "" or cfg["stage"] != "final"):
        sys.exit("STOP: --final needs stage 'final' in the config and a clean, committed working tree.")
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path("results/07_supervisor_v2") / ts
    out.mkdir(parents=True, exist_ok=False)
    info = {"timestamp": ts, "config": args.config, "final": args.final, "seed": cfg["seed"],
            "git_hash": git("rev-parse", "HEAD"), "git_dirty": git("status", "--porcelain") != "",
            "python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__}
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))

    df = build_all_cases(cfg, participants)        # label-free decisions stored before eval scoring
    df, qp = learned(df, cfg)                      # quality + v1 models: fit participants only
    df, pols = apply_policies(df, cfg)
    df.to_csv(out / "cases.csv", index=False)
    text, P = summarise(df, qp, pols, cfg, info)
    (out / "summary.md").write_text(text, encoding="utf-8")
    figure(P, out / "burden_vs_loss.png")
    info["n_cases"] = len(df)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"Done. {len(df)} reported cases -> {out}")


if __name__ == "__main__":
    main()
