"""06 - Can a label-free supervisor tell when renormalisation is insufficient (P1) or harmful (P3)?

Run from the repo root:  python scripts\\06_supervisor_p1p3.py  [--config configs\\supervisor_p1p3.json]

Design in one paragraph (full rationale: DESIGN.md)
  Decoder: LDA on day-1 (session 1) trials 1-4, standardised with day-1 stats, then frozen.
  Case = participant x base x perturbation x repeat.
    base s1 = same day, calib trial 5, eval trials 6-7   (negative control: no electrode re-placement)
    base s2/s3 = day 8 / day 29, calib trial 1, eval trials 2-7 (natural re-placement shift)
    perturbations on raw EMG (s1 and s2): gain_global, gain_channel, dead_channel, noise,
    rotation (ring shifted by 1 electrode), prev_subset / prev_rest_heavy (lopsided calibration),
    transient (burst in calibration only).
  Supervisor sees ONLY the unlabelled calibration windows (CalibInput), day-1 reference stats and
  the frozen decoder. It outputs RENORMALISE / DO_NOT_RENORMALISE / ABSTAIN plus a P1 flag.
  Eval labels (trials after calibration) are used only afterwards to define the true outcome:
    d = renorm - static. P3_HARMFUL if d < -0.03; else if d > +0.03: RESTORES if renorm >= day1 - 0.10
    else P1_INSUFFICIENT; else INTERVENTION_UNNECESSARY if static >= day1 - 0.10 else NO_EFFECT.
  Supervisor = 3 logistic regressions on indicators (p_harm, p_gain, p_insufficient), fitted on dev
  participants only (leave-one-participant-out with 5 participants -> EXPLORATORY).
  Compared: static, always-renorm, conventional rule (quality OK + confidence drop), supervisor on
  all indicators / each indicator group / each single indicator, oracle (upper bound only).
  ABSTAIN falls back to the static decoder (keeps the device as is while gathering more evidence).
Outputs: results/06_supervisor_p1p3/<timestamp>/ cases.csv, summary.md, p_harm_vs_delta.png,
  config_used.json, run_info.json (git hash, seed, versions).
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

sys.path.insert(0, ".")
from src.grabmyo import load_trial, windows, features  # noqa: E402
from src import supervisor as sv  # noqa: E402

DETERMINISTIC = {"none", "gain_global", "rotation"}   # one repeat is enough
CALIB_ONLY = {"none", "prev_subset", "prev_rest_heavy"}  # raw signal unchanged


# ---------------- data ----------------
def trial_record(raw):
    return features(windows(raw)), np.sqrt((raw ** 2).mean(0))


def load_participant(p, cfg):
    """Load every trial once. Raw EMG is cached only where a raw perturbation is needed."""
    gestures = range(1, sv.K + 1)
    tr = cfg["train"]
    X1, y1, rms1 = [], [], []
    for g in gestures:
        for t in tr["trials"]:
            f, r = trial_record(load_trial(tr["session"], p, g, t, root=cfg["data_root"]))
            X1.append(f); y1 += [g] * len(f); rms1.append(r)
    bases = {}
    for b, spec in cfg["bases"].items():
        need_raw = any(cfg["conditions"][c]["type"] not in CALIB_ONLY for c in cfg["design"][b])
        cache = {}
        for g in gestures:
            for t in [spec["calib_trial"]] + spec["eval_trials"]:
                raw = load_trial(spec["session"], p, g, t, root=cfg["data_root"])
                f, r = trial_record(raw)
                cache[(g, t)] = {"f": f, "rms": r, "raw": raw.astype(np.float32) if need_raw else None}
        bases[b] = cache
    return np.vstack(X1), np.array(y1), np.array(rms1), bases


def get_trial(cache, g, t, cond, draw, phase, rng, cfg):
    rec = cache[(g, t)]
    if cond["type"] in CALIB_ONLY or (cond["type"] == "transient" and phase == "eval"):
        return rec["f"], rec["rms"]
    raw = sv.apply_raw(rec["raw"].astype(np.float64), cond, draw, phase, rng, cfg["rings"], cfg["fs"])
    return trial_record(raw)


def calib_gestures(cond, rng, rest):
    allg = np.arange(1, sv.K + 1)
    if cond["type"] == "prev_subset":
        return sorted(rng.choice(allg, cond["n_gestures"], replace=False))
    if cond["type"] == "prev_rest_heavy":
        active = rng.choice(allg[allg != rest], cond["n_active"], replace=False)
        return [rest] * cond["rest_copies"] + sorted(active)
    return list(allg)


def build_case(p, b, cname, rep, cache, dec, ref, X1, y1, cfg):
    """Returns one row. Indicators are computed BEFORE any evaluation label is touched."""
    cond, spec = cfg["conditions"][cname], cfg["bases"][b]
    key = [cfg["seed"], p, list(cfg["bases"]).index(b), list(cfg["conditions"]).index(cname), rep]
    rng = np.random.default_rng(key)
    draw = sv.draw_perturbation(cond, rng, ref.rms)
    gs = calib_gestures(cond, rng, cfg["rest_gesture"])
    n_tr = max(1, round(cond.get("frac_segments", 0) * len(gs)))
    hit = set(rng.choice(len(gs), n_tr, replace=False)) if cond["type"] == "transient" else set()
    Xc, seg, rms = [], [], []
    for i, g in enumerate(gs):
        c = cond if (cond["type"] != "transient" or i in hit) else cfg["conditions"]["none"]
        f, r = get_trial(cache, g, spec["calib_trial"], c, draw, "calib", rng, cfg)
        Xc.append(f); seg += [i] * len(f); rms.append(r)
    calib = sv.CalibInput(np.vstack(Xc), np.array(seg), np.array(rms))   # gesture ids dropped here

    # ---- supervisor side: label-free ----
    ind = sv.indicators(calib, ref, dec, cfg, np.random.default_rng(key + [1]))
    conv = sv.conventional(ind, ref.conf, cfg["conventional"]["conf_drop"])

    # ---- evaluation side: labels used only from here on ----
    Xe, ye = [], []
    for g in range(1, sv.K + 1):
        for t in spec["eval_trials"]:
            f, _ = get_trial(cache, g, t, cond, draw, "eval", rng, cfg)
            Xe.append(f); ye += [g] * len(f)
    ev = sv.EvalSet(np.vstack(Xe), np.array(ye))
    static, renorm = sv.score_case(dec, calib, ev)
    st2, remapped, dropped = sv.stage2_bacc(calib, ref, X1, y1, ev, cfg)
    return {"participant": p, "base": b, "condition": cname, "rep": rep, **ind,
            "dec_conventional": conv, "ev_static": static, "ev_renorm": renorm,
            "ev_stage2": st2, "stage2_remapped": remapped, "stage2_dropped_ch": dropped}


def build_all_cases(cfg):
    rows = []
    for p in cfg["participants"]:
        t0 = time.time()
        X1, y1, rms1, bases = load_participant(p, cfg)
        dec = sv.fit_decoder(X1, y1)
        s1 = cfg["bases"]["s1"]
        f5 = np.vstack([bases["s1"][(g, s1["calib_trial"])]["f"] for g in range(1, sv.K + 1)])
        ref = sv.make_ref(X1, rms1, dec, f5, np.random.default_rng([cfg["seed"], p]),
                          cfg["indicators"]["mmd_n"])
        # day-1 reference accuracy: static decoder on unperturbed s1 eval trials (training-day labels)
        Xe = np.vstack([bases["s1"][(g, t)]["f"] for g in range(1, sv.K + 1) for t in s1["eval_trials"]])
        ye = np.repeat([g for g in range(1, sv.K + 1) for _ in s1["eval_trials"]],
                       [len(bases["s1"][(g, t)]["f"]) for g in range(1, sv.K + 1) for t in s1["eval_trials"]])
        day1 = sv.balanced_accuracy_score(ye, dec.predict(Xe))
        for b, conds in cfg["design"].items():
            for cname in conds:
                n_rep = 1 if cname in DETERMINISTIC else cfg["n_reps_random"]
                for rep in range(n_rep):
                    row = build_case(p, b, cname, rep, bases[b], dec, ref, X1, y1, cfg)
                    rows.append({**row, "day1_ref": day1, "conf_ref": ref.conf})
        print(f"P{p}: {sum(r['participant'] == p for r in rows)} cases, day1 {day1:.2f}, "
              f"{time.time() - t0:.0f}s")
        del bases
    return pd.DataFrame(rows)


# ---------------- ground truth + supervisor (LOPO) ----------------
def add_truth(df, th):
    df["delta"] = df.ev_renorm - df.ev_static
    df["outcome"] = [sv.true_outcome(s, r, d, th) for s, r, d in zip(df.ev_static, df.ev_renorm, df.day1_ref)]
    df["optimal"] = df.outcome.map(sv.OPTIMAL)
    df["ev_oracle"] = np.maximum(df.ev_static, df.ev_renorm)
    return df


def folds(cfg):
    P = cfg["participants"]
    if cfg["split"]["mode"] == "fixed":
        return [(cfg["split"]["dev"], cfg["split"]["test"])]
    return [([q for q in P if q != p], [p]) for p in P]


def run_supervisors(df, cfg):
    """Fit on dev participants' cases, decide for test participants from indicators only."""
    th, s = cfg["thresholds"], cfg["supervisor"]
    models = {"sup_all": sv.ALL_INDICATORS, **{f"sup_{g}": c for g, c in sv.GROUPS.items()},
              **{f"ind_{i}": [i] for i in sv.ALL_INDICATORS}}
    probs = {m: {k: np.full(len(df), np.nan) for k in ("harm", "gain", "insuff")} for m in models}
    dec = {m: np.empty(len(df), dtype=object) for m in models}
    for dev, test in folds(cfg):
        assert not set(dev) & set(test), "dev/test participant overlap"
        D, T = df.participant.isin(dev).values, df.participant.isin(test).values
        targets = {"harm": (df.delta[D] < th["harm_delta"]).values,
                   "gain": (df.delta[D] > th["benefit_delta"]).values,
                   "insuff": (df.ev_renorm[D] < df.day1_ref[D] - th["acceptable_margin"]).values}
        for m, cols in models.items():
            XT = df.loc[T, cols].values          # test side: indicators only
            for k, t in targets.items():
                probs[m][k][T] = sv.fit_prob(df.loc[D, cols].values, t, s["C"]).predict_proba(XT)[:, 1]
            dec[m][T] = [sv.decide(h, g, s["p_threshold"], s["abstain_band"])
                         for h, g in zip(probs[m]["harm"][T], probs[m]["gain"][T])]
    for m in models:
        df[f"dec_{m}"] = dec[m]
    for m in ["sup_all", *[f"sup_{g}" for g in sv.GROUPS]]:
        for k in ("harm", "gain", "insuff"):
            df[f"p_{k}_{m}"] = probs[m][k]
    df["p1_flag_sup_all"] = (df.dec_sup_all == sv.RENORM) & (df.p_insuff_sup_all >= s["p_threshold"])
    df["dec_static"], df["dec_always_renorm"], df["dec_oracle"] = sv.DO_NOT, sv.RENORM, df.optimal
    return df, probs


# ---------------- metrics ----------------
def achieved(df, pol):
    return np.where(df[f"dec_{pol}"] == sv.RENORM, df.ev_renorm, df.ev_static)


def boot(df, fn, cfg):
    """Point estimate + 95% percentile CI, resampling participants with replacement."""
    rng = np.random.default_rng(cfg["seed"] + 7)
    groups = [np.where(df.participant.values == p)[0] for p in df.participant.unique()]
    est, vals = fn(np.arange(len(df))), []
    for _ in range(cfg["n_bootstrap"]):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(fn(idx))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5]) if np.isfinite(vals).any() else (np.nan, np.nan)
    return est, lo, hi


def rate(mask, cond):
    return float(mask[cond].mean()) if cond.sum() else np.nan


def policy_row(df, pol, cfg):
    d, a = df[f"dec_{pol}"].values, achieved(df, pol)
    est, lo, hi = boot(df, lambda i: a[i].mean(), cfg)
    opt_do, opt_rn, p3 = df.optimal.values == sv.DO_NOT, df.optimal.values == sv.RENORM, df.outcome.values == "P3_HARMFUL"
    acted = d != sv.ABSTAIN
    return {"policy": pol, "mean_bacc [95% CI]": f"{est:.3f} [{lo:.3f}, {hi:.3f}]",
            "regret_vs_oracle": f"{(df.ev_oracle.values - a).mean():.3f}",
            "false_intervention": f"{rate(d == sv.RENORM, opt_do):.2f}",
            "missed_intervention": f"{rate(d == sv.DO_NOT, opt_rn):.2f}",
            "renorm_when_P3": f"{rate(d == sv.RENORM, p3):.2f}",
            "harmful_decision": f"{(df.ev_oracle.values - a > cfg['thresholds']['regret_harmful']).mean():.2f}",
            "abstain": f"{(~acted).mean():.2f}",
            "correct_when_acting": f"{rate(d == df.optimal.values, acted):.2f}"}


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def ci_str(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def verdict_auc(t, c):
    if t[0] >= c["auc_supported"] and t[1] > 0.5:
        return "SUPPORTED"
    return "REJECTED" if t[2] < c["auc_rejected_upper"] else "UNRESOLVED"


def verdict_diff(t, margin):
    if t[0] >= margin and t[1] > 0:
        return "SUPPORTED"
    return "REJECTED" if t[2] < 0 else "UNRESOLVED"


def summarise(df, probs, cfg, info):
    c, th = cfg["criteria"], cfg["thresholds"]
    n_p = df.participant.nunique()
    L = [f"# 06 Supervisor P1/P3 - {info['timestamp']}", ""]
    if n_p < cfg["min_participants_confirmatory"]:
        L += [f"**EXPLORATORY: n = {n_p} participants ({cfg['split']['mode']}); CIs from a participant "
              f"bootstrap with n = {n_p} are rough. Nothing here is confirmatory.**", ""]
    L += [f"Cases: {len(df)}. Thresholds: harm d < {th['harm_delta']}, benefit d > {th['benefit_delta']}, "
          f"acceptable >= day1 - {th['acceptable_margin']}. ABSTAIN -> static decoder.", ""]

    # 1 condition-by-condition
    g = df.groupby(["base", "condition"], sort=False)
    rows = []
    for (b, cn), x in g:
        r = {"base": b, "condition": cn, "n": len(x), "static": x.ev_static.mean(), "renorm": x.ev_renorm.mean(),
             "stage2": x.ev_stage2.mean(), "oracle": x.ev_oracle.mean(), "supervisor": achieved(x, "sup_all").mean()}
        r.update({o[:12]: int((x.outcome == o).sum()) for o in sv.OUTCOMES})
        acted = x.dec_sup_all != sv.ABSTAIN
        r["sup_wrong"] = f"{((x.dec_sup_all != x.optimal) & acted).mean():.2f}"
        r["sup_abstain"] = f"{(~acted).mean():.2f}"
        rows.append(r)
    cond = pd.DataFrame(rows)
    L += ["## 1. Condition by condition (mean bacc; outcome counts; supervisor error rate)", md(cond), ""]

    # 2 policies
    pols = ["static", "always_renorm", "conventional", "sup_all", *[f"sup_{k}" for k in sv.GROUPS], "oracle"]
    L += ["## 2. Policy comparison (all cases)", md(pd.DataFrame([policy_row(df, p, cfg) for p in pols])), ""]
    a2 = np.where(df.p1_flag_sup_all, df.ev_stage2, achieved(df, "sup_all"))
    L += [f"Supervisor + stage 2 on P1 flag: mean bacc {ci_str(boot(df, lambda i: a2[i].mean(), cfg))}", ""]

    # 3 confusion
    conf = pd.crosstab(df.outcome, df.dec_sup_all).reindex(index=sv.OUTCOMES, columns=[sv.RENORM, sv.DO_NOT, sv.ABSTAIN], fill_value=0)
    conf.insert(0, "optimal", [sv.OPTIMAL[o] for o in conf.index])
    L += ["## 3. Supervisor confusion matrix (rows: true outcome, cols: decision)", md(conf.reset_index()), ""]

    # 4 P3 / P1 detection
    p3 = (df.outcome == "P3_HARMFUL").values
    r = df.outcome.isin(["P1_INSUFFICIENT", "RESTORES"]).values
    p1 = (df.outcome == "P1_INSUFFICIENT").values
    det = []
    for m in ["sup_all", *[f"sup_{k}" for k in sv.GROUPS]]:
        ph, pi = df[f"p_harm_{m}"].values, df[f"p_insuff_{m}"].values
        a3 = boot(df, lambda i: sv.auc(p3[i], ph[i]), cfg)
        a1 = boot(df[r], lambda i: sv.auc(p1[r][i], pi[r][i]), cfg)
        fh, fi = ph >= cfg["supervisor"]["p_threshold"], pi >= cfg["supervisor"]["p_threshold"]
        det.append({"model": m, "n_P3": int(p3.sum()), "P3_AUC": ci_str(a3),
                    "P3_sens": f"{rate(fh, p3):.2f}", "P3_spec": f"{rate(~fh, ~p3):.2f}",
                    "n_P1/n_RESTORES": f"{int(p1.sum())}/{int(r.sum() - p1.sum())}",
                    "P1_AUC (vs RESTORES)": ci_str(a1),
                    "P1_sens": f"{rate(fi, p1):.2f}", "P1_spec (in RESTORES)": f"{rate(~fi, r & ~p1):.2f}"})
        if m == "sup_all":
            auc3_all, auc1_all = a3, a1
    L += ["## 4. P3 (harm) and P1 (insufficient) detection, out-of-fold", md(pd.DataFrame(det)), ""]

    # 5 single indicators vs combined
    ind_rows = []
    for i in sv.ALL_INDICATORS:
        m = f"ind_{i}"
        ind_rows.append({"indicator": i, "P3_AUC": sv.auc(p3, probs[m]["harm"]),
                         "gain_AUC": sv.auc(df.delta.values > th["benefit_delta"], probs[m]["gain"]),
                         "P1_AUC": sv.auc(p1[r], probs[m]["insuff"][r]),
                         "policy_bacc": achieved(df, m).mean(),
                         "abstain": float((df[f"dec_{m}"] == sv.ABSTAIN).mean())})
    ind = pd.DataFrame(ind_rows).sort_values("P3_AUC", ascending=False)
    L += ["## 5. Single indicators (each alone through the same pipeline) vs combined",
          md(ind), f"Combined (sup_all): P3_AUC {auc3_all[0]:.3f}, P1_AUC {auc1_all[0]:.3f}, "
          f"policy_bacc {achieved(df, 'sup_all').mean():.3f}. Best single indicator is picked on test data, "
          "so the comparison favours single indicators.", ""]

    # 6 controls, transient, prevalence false alarms
    ctl = []
    for (b, cn), x in g:
        if cn not in ("none", "transient", "prev_subset", "prev_rest_heavy"):
            continue
        a = achieved(x, "sup_all")
        ctl.append({"base": b, "condition": cn, "n": len(x),
                    "false_intervention": rate(x.dec_sup_all.values == sv.RENORM, x.optimal.values == sv.DO_NOT),
                    "harmful_decision": float((x.ev_oracle.values - a > th["regret_harmful"]).mean()),
                    "P3_false_alarm": rate(x.p_harm_sup_all.values >= cfg["supervisor"]["p_threshold"], x.outcome.values != "P3_HARMFUL"),
                    "P1_false_alarm": rate(x.p1_flag_sup_all.values, x.outcome.values != "P1_INSUFFICIENT"),
                    "abstain": float((x.dec_sup_all == sv.ABSTAIN).mean())})
    L += ["## 6. Negative controls, transients, prevalence changes (supervisor sup_all)",
          md(pd.DataFrame(ctl)), ""]

    # 7 indistinguishable outcome pairs
    pair_rows = []
    for i, o1 in enumerate(sv.OUTCOMES):
        for o2 in sv.OUTCOMES[i + 1:]:
            sub = df[df.outcome.isin([o1, o2])]
            if min((sub.outcome == o1).sum(), (sub.outcome == o2).sum()) < 5 or sub.participant.nunique() < 2:
                continue
            s = np.full(len(sub), np.nan)
            for dev, test in folds(cfg):
                D, T = sub.participant.isin(dev).values, sub.participant.isin(test).values
                if T.any():
                    s[T] = sv.fit_prob(sub.loc[D, sv.ALL_INDICATORS].values, (sub.outcome[D] == o1).values,
                                       cfg["supervisor"]["C"]).predict_proba(sub.loc[T, sv.ALL_INDICATORS].values)[:, 1]
            a = sv.auc((sub.outcome == o1).values, s)
            pair_rows.append({"pair": f"{o1} vs {o2}", "n": f"{(sub.outcome == o1).sum()}/{(sub.outcome == o2).sum()}",
                              "AUC_all_indicators": a,
                              "indistinguishable": "YES" if not a >= c["indistinguishable_auc"] else "no"})
    L += ["## 7. Which true outcomes are observationally indistinguishable without labels? (LOPO AUC)",
          md(pd.DataFrame(pair_rows)) if pair_rows else "Too few cases per outcome pair.", ""]

    # 8 stage 2
    st = df[df.outcome == "P1_INSUFFICIENT"].groupby(["base", "condition"]).agg(
        n=("delta", "size"), renorm=("ev_renorm", "mean"), stage2=("ev_stage2", "mean"),
        remapped=("stage2_remapped", "mean"), dropped_ch=("stage2_dropped_ch", "mean")).reset_index()
    L += ["## 8. Stage 2 (ring re-map + drop flagged channels + renorm) on true P1 cases",
          md(st) if len(st) else "No P1 cases.", ""]

    # 9 hypotheses with pre-specified criteria
    a_sup = achieved(df, "sup_all")
    a_st, a_rn, a_cv = df.ev_static.values, df.ev_renorm.values, achieved(df, "conventional")
    fixed = boot(df, lambda i: a_sup[i].mean() - max(a_st[i].mean(), a_rn[i].mean()), cfg)
    vconv = boot(df, lambda i: a_sup[i].mean() - a_cv[i].mean(), cfg)
    best_single = ind.P3_AUC.max()
    combo = auc3_all[0] - best_single
    neg = df[(df.base == "s1") & (df.condition == "none")]
    harm_neg = float((neg.ev_oracle.values - achieved(neg, "sup_all") > th["regret_harmful"]).mean()) if len(neg) else np.nan
    tr = df[df.condition == "transient"]
    base_none = df[(df.condition == "none") & df.base.isin(tr.base.unique())]
    hr = lambda x: float((x.ev_oracle.values - achieved(x, "sup_all") > th["regret_harmful"]).mean())
    tr_excess = hr(tr) - hr(base_none) if len(tr) and len(base_none) else np.nan
    abst = float((df.dec_sup_all == sv.ABSTAIN).mean())
    H = [
        ("H-P3: harm is detectable before acting", f"P3 AUC >= {c['auc_supported']} & CI low > 0.5; rejected if CI high < {c['auc_rejected_upper']}", ci_str(auc3_all), verdict_auc(auc3_all, c)),
        ("H-P1: insufficiency is detectable (P1 vs RESTORES)", "same as H-P3", ci_str(auc1_all), verdict_auc(auc1_all, c)),
        ("H-fixed: supervisor beats best fixed policy", f"diff >= {c['policy_margin']} & CI low > 0; rejected if CI high < 0", ci_str(fixed), verdict_diff(fixed, c["policy_margin"])),
        ("H-conv: supervisor beats conventional rule", "same", ci_str(vconv), verdict_diff(vconv, c["policy_margin"])),
        ("H-combo: combining indicators beats best single", f"P3 AUC gain >= {c['combo_margin']}; rejected if < 0", f"{combo:.3f}", "SUPPORTED" if combo >= c["combo_margin"] else ("REJECTED" if combo < 0 else "UNRESOLVED")),
        ("H-safe: negative control rarely harmed", f"harmful-decision rate <= {c['max_harm_rate_controls']}", f"{harm_neg:.2f}", "SUPPORTED" if harm_neg <= c["max_harm_rate_controls"] else "REJECTED"),
        ("H-transient: transients do not cause harmful decisions", f"excess harmful rate vs 'none' <= {c['max_transient_excess']}", f"{tr_excess:.2f}", "SUPPORTED" if tr_excess <= c["max_transient_excess"] else "REJECTED"),
        ("H-abstain: abstains acceptably rarely", f"abstain rate <= {c['max_abstain_rate']}", f"{abst:.2f}", "SUPPORTED" if abst <= c["max_abstain_rate"] else "REJECTED"),
    ]
    L += ["## 9. Hypotheses (criteria fixed in config before the run)",
          md(pd.DataFrame(H, columns=["hypothesis", "criterion", "estimate [95% CI]", "verdict"])), "",
          f"Verdicts with n = {n_p} participants are exploratory signals for the design of the confirmatory run, not findings."]
    return "\n".join(L)


def figure(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for o in sv.OUTCOMES:
        x = df[df.outcome == o]
        ax.scatter(x.p_harm_sup_all, x.delta, s=14, label=f"{o} ({len(x)})")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("out-of-fold p_harm (label-free supervisor)")
    ax.set_ylabel("renorm - static (bacc, from eval labels)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/supervisor_p1p3.json")
    cfg_path = Path(ap.parse_args().config)
    cfg = json.loads(cfg_path.read_text())
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path("results/06_supervisor_p1p3") / ts
    out.mkdir(parents=True, exist_ok=False)

    def git(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return "unknown"

    info = {"timestamp": ts, "config": str(cfg_path), "seed": cfg["seed"], "git_hash": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain")), "python": platform.python_version(),
            "numpy": np.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__}
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))

    df = build_all_cases(cfg)                       # label-free indicators + eval scores
    df = add_truth(df, cfg["thresholds"])           # true outcomes from eval labels
    df, probs = run_supervisors(df, cfg)            # LOPO: fit on dev, decide on test
    df.to_csv(out / "cases.csv", index=False)
    (out / "summary.md").write_text(summarise(df, probs, cfg, info), encoding="utf-8")
    figure(df, out / "p_harm_vs_delta.png")
    info["n_cases"] = len(df)
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"Done. {len(df)} cases -> {out}")


if __name__ == "__main__":
    main()
