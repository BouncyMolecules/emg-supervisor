# 06 Supervisor P1/P3: design (exploratory, n = 5, leave-one-participant-out)

**Question.** Can a supervisor that never sees labels tell, for each participant × session × condition, whether renorm is enough, insufficient (P1) or harmful (P3)? It must choose RENORMALISE, DO_NOT_RENORMALISE or ABSTAIN, and flag P1.

**Case.** participant × base × condition × repeat (3 repeats for random conditions, 1 for deterministic ones; about 43 cases per participant, about 215 in total). The frozen decoder is an LDA trained on s1 trials 1–4. Calibration is one unlabelled trial per gesture (s1: trial 5; s2/s3: trial 1). Evaluation uses the remaining trials (s1: 6–7; s2/s3: 2–7). Those labels are used only after the decision, to define the true outcome.

## Conditions (minimal set: each one is there to separate explanations)
| Condition (where) | Why it's in | Expected outcome |
|---|---|---|
| none on s1 | Negative control: same day, no re-placement | INTERVENTION_UNNECESSARY (false-intervention test) |
| none on s2, s3 | The real question: natural re-placement shift | Mixed, which is the point |
| gain_global ×0.5 | Positive control: renorm fixes it exactly | RESTORES (if not, the pipeline is broken) |
| gain_channel (7 ch, ×0.32–3.2) | Correctable but looks like a quality problem: false alarms of quality rules | RESTORES |
| dead_channel (3 ch → 1 % noise) | Renorm can't fix lost information | P1, or P3 |
| noise (4 ch, 0 dB) | Additive, not multiplicative, change | P1 / NO_EFFECT |
| rotation (each ring +1 electrode) | Displacement: wrong channel identity, which renorm can't fix | P1 / NO_EFFECT; stage-2 re-map should fix it |
| prev_subset (8/17 gestures in calibration) | Lopsided calibration (seen: P3 s2 0.66 < 0.72) | P3 candidate |
| prev_rest_heavy (rest ×4 + 3 gestures) | Rest-only renorm collapsed earlier | P3 |
| transient (0.5 s 3 Hz burst, 10× RMS, in 25 % of calibration trials only) | Does a passing disturbance cause a harmful decision? | P3 |
Synthetic perturbations go on raw EMG on s1 (isolated effect) and s2 (on top of the natural shift). Same draw for calibration and evaluation, except transient and prevalence, which affect calibration only. **Missing:** posture/limb position (not in GRABMyo), sweat/impedance drift over a session, real motion artefacts, saturation (no ADC limit known).

## Outcomes (from eval labels, thresholds fixed in config)
d = renorm − static (balanced accuracy); acceptable = day-1 reference − 0.10 (day-1 ref = static on unperturbed s1 trials 6–7).
- **P3_HARMFUL:** d < −0.03 → optimal DO_NOT
- **RESTORES:** d > +0.03 and renorm ≥ acceptable → RENORM
- **P1_INSUFFICIENT:** d > +0.03 and renorm < acceptable → RENORM + escalate
- **INTERVENTION_UNNECESSARY:** |d| ≤ 0.03 and static ≥ acceptable → DO_NOT
- **NO_EFFECT:** |d| ≤ 0.03 and static < acceptable → DO_NOT + escalate

## Supervisor
**Inputs.** Only the `CalibInput` (unlabelled windows, recording/segment ids, raw RMS), the `DayOneRef` and the frozen decoder. It has no label field, and the indicators are computed before any eval label is read.

**17 indicators in 3 groups:**
- *signal:* global gain, gain spread, bad (flat or hot) channels, standardised mean shift, correlation-matrix change, burst ratio, MMD vs day 1
- *decoder:* confidence, entropy, flip rate, predicted-class entropy
- *renorm comparison:* static/renorm agreement, Δconfidence, Δentropy, Δflip, predicted-class entropy after renorm, MMD after renorm

**Models.** Three L2 logistic regressions (balanced): p_harm (d < −0.03), p_gain (d > +0.03), p_insufficient (renorm < acceptable). They're fitted on dev participants only and evaluated on the held-out participant.

**Decision rule:**
- p_harm ≥ 0.65 → DO_NOT
- p_gain ≥ 0.65 and p_harm ≤ 0.35 → RENORM
- both ≤ 0.35 → DO_NOT
- otherwise → ABSTAIN, which falls back to static

P1 flag = RENORM and p_insufficient ≥ 0.5.

**Policies compared:**
- static
- always-renorm
- conventional (renorm if no bad channel and confidence < day-1 confidence − 0.05)
- supervisor with all indicators / each group / each single indicator
- oracle (upper bound only)

**Stage 2 (cheap, P1 only):** label-free ring re-map (circular shift that best matches the day-1 RMS profile), plus dropping flagged channels (decoder refit on day-1 labels), plus renorm.

## Statistics and leakage
- Bootstrap over participants (2000 resamples). Everything is labelled EXPLORATORY while n < 20.
- Fixed seed per case, so every policy sees identical cases.
- Folds are asserted to be disjoint.
- With 43 participants, set `split.mode = "fixed"` with a dev/test list chosen before the run.
- The confirmatory holdout isn't touched (only participants 1–5 are used).

## Pre-specified verdicts (summary.md §9)
| Hypothesis | Supported if | Rejected if |
|---|---|---|
| H-P3, H-P1 | AUC ≥ 0.70 and CI low > 0.5 | CI high < 0.60 |
| H-fixed / H-conv: supervisor beats best fixed / conventional policy | +0.02 bacc, CI low > 0 | CI high < 0 |
| H-combo | P3-AUC gain ≥ 0.05 over best single indicator | gain < 0 |

Also tested: harmful-decision rate on the negative control ≤ 0.10, transient excess ≤ 0.10, abstain ≤ 0.30. **Falsification:** if H-P3 is rejected, the supervisor can't foresee harm and has to rely on a safe default (prompted balanced routine + rollback). If H-fixed is rejected, "always renorm after a balanced routine" is the better design.

## Critical limits (read before trusting any result)
1. **Most P3 cases are made by us**, from calibration content (lopsided, transient). With a balanced, clean calibration, natural P3 is rare (1/10 so far). So P3 detection mostly measures "is the calibration unrepresentative?", not natural harm.
2. **P1 vs NO_EFFECT, and P3 among natural cases, may be observationally indistinguishable.** A real change in class boundaries (the user moves differently) and a feature-scaling error can produce the same unlabelled statistics. §7 reports which outcome pairs have LOPO AUC < 0.60. If natural P3 is indistinguishable, the **minimal extra measurement** is a few prompted, known-gesture reps (e.g. 3 gestures × 1 rep) as a label-light check after renorm. Next best is a second calibration trial for consistency (renorm stats from trial 1 vs trial 2).
3. **n = 5, about 215 correlated cases.** Logistic regression on 17 indicators can overfit. Group models and single indicators are the guard. The P1 rate depends on the 0.10 margin; P2's weak day-1 (0.69) makes "acceptable" easy to reach.
4. Ring layout (0–7, 8–15, 16–21, 22–27) is an **assumption**. Check it in the GRABMyo docs before running rotation or stage 2.

## Decisions for Ella before running
1. Thresholds: harm −0.03 / benefit +0.03 / acceptable day-1 − 0.10 / abstain band 0.15.
2. ABSTAIN falls back to static (the alternative is "re-prompt a second calibration trial", which isn't simulated).
3. Perturbation strengths in the config (gain ×0.5, 3 dead channels, 0 dB noise, +1 rotation, 8/17 gestures, transient 10×).
4. Keep stage 2 in, or drop it.
5. Ring layout as above (verify).
6. Freeze the config with a git commit **before** the first real run.
