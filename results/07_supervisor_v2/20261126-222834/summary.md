# 07 Supervisor v2 - 20261126-222834 (stage A)

Fit participants: [1, 2, 3, 4, 5]. Reported participants: [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] (n = 16, 784 cases). Final-test participants locked: True.

**EXPLORATORY: n = 16 participants. Participant-bootstrap CIs are rough.**

## 1. Default renormalisation (natural re-donning cases only, s2/s3 'none')
- improved (d > 0.03): 26/32; harmful (d < -0.03): 1/32, 95% CP CI of harm rate [0.001, 0.162] (cases are clustered: 2 days per participant)
- participants with harm on any natural day: 1/16, CP CI [0.002, 0.302]
- negative control (s1 none) renorm harmful: 0/16 -> false-intervention risk if renorm is the default

Where renorm is harmful, and how often v2_verified chose something other than plain renorm:
| condition | n | renorm_harmful | v2_not_plain_renorm_when_harmful |
|---|---|---|---|
| dead_channel | 96 | 0.260 | 1.000 |
| gain_channel | 96 | 0.000 | nan |
| gain_global | 32 | 0.000 | nan |
| noise | 96 | 0.000 | nan |
| none | 48 | 0.021 | 0.000 |
| rest_instead | 96 | 0.146 | 0.643 |
| rotation | 32 | 0.062 | 1.000 |
| transient | 96 | 0.583 | 0.696 |
| weak_channel | 96 | 0.000 | nan |
| wrong_gesture | 96 | 0.135 | 0.769 |

## 2. Calibration-quality checks (held-out participants; target bad = by construction, harm = renorm d < -0.03)
| feature set | AUC_bad | AUC_harm |
|---|---|---|
| prev_entropy_static | 0.869 [0.841, 0.898] | 0.782 [0.727, 0.834] |
| burst_ratio | 0.696 [0.669, 0.725] | 0.676 [0.606, 0.749] |
| agree | 0.907 [0.882, 0.930] | 0.689 [0.639, 0.736] |
| joint3 | 0.931 [0.914, 0.947] | 0.802 [0.737, 0.863] |
| joint3+segment | 0.965 [0.953, 0.976] | 0.815 [0.753, 0.869] |
| joint3-minus-prev_entropy_static | 0.931 [0.914, 0.947] | 0.739 [0.674, 0.799] |
| joint3-minus-burst_ratio | 0.904 [0.878, 0.928] | 0.798 [0.737, 0.855] |
| joint3-minus-agree | 0.888 [0.868, 0.908] | 0.793 [0.733, 0.849] |

Drop-one contribution within the joint model (bad calibration):
| indicator | AUC_loss_if_removed | contributes |
|---|---|---|
| prev_entropy_static | -0.000 [-0.001, 0.000] | not shown |
| burst_ratio | 0.027 [0.010, 0.045] | yes |
| agree | 0.043 [0.028, 0.057] | yes |

Quality verdict and targeted repeat by condition:
| base | condition | n | quality_fail | repeat_requested | fail_after_repeat |
|---|---|---|---|---|---|
| s1 | none | 16 | 1.000 | 0.062 | 1.000 |
| s1 | gain_global | 16 | 0.438 | 0.062 | 0.438 |
| s1 | gain_channel | 48 | 0.125 | 0.062 | 0.125 |
| s1 | weak_channel | 48 | 0.396 | 0.062 | 0.396 |
| s1 | dead_channel | 48 | 0.083 | 0.062 | 0.083 |
| s1 | noise | 48 | 0.000 | 0.167 | 0.000 |
| s1 | rotation | 16 | 0.312 | 0.062 | 0.312 |
| s1 | wrong_gesture | 48 | 1.000 | 0.042 | 1.000 |
| s1 | rest_instead | 48 | 1.000 | 1.000 | 1.000 |
| s1 | transient | 48 | 1.000 | 0.979 | 1.000 |
| s2 | none | 16 | 0.562 | 0.062 | 0.562 |
| s2 | gain_global | 16 | 0.188 | 0.062 | 0.188 |
| s2 | gain_channel | 48 | 0.021 | 0.062 | 0.021 |
| s2 | weak_channel | 48 | 0.125 | 0.062 | 0.125 |
| s2 | dead_channel | 48 | 0.000 | 0.062 | 0.000 |
| s2 | noise | 48 | 0.000 | 0.104 | 0.000 |
| s2 | rotation | 16 | 0.188 | 0.062 | 0.188 |
| s2 | wrong_gesture | 48 | 0.562 | 0.042 | 0.562 |
| s2 | rest_instead | 48 | 0.750 | 1.000 | 0.562 |
| s2 | transient | 48 | 0.979 | 1.000 | 0.562 |
| s3 | none | 16 | 0.562 | 0.188 | 0.562 |

## 3. Diagnosis vs intervention (after repeat; v2_verified commits)
Channel failure (dead/noise): channel-level sensitivity 0.43, precision 1.00; cases without true failure with any confirmed channel: 0.00; weak (benign) channels confirmed as failed: 0.00

| base | condition | confirmed_ch | suspected_ch | drop_committed | rotation_confirmed | remap_committed |
|---|---|---|---|---|---|---|
| s1 | none | 0.000 | 0.125 | 0.000 | 0.000 | 0.000 |
| s1 | gain_global | 0.000 | 0.125 | 0.000 | 0.000 | 0.000 |
| s1 | gain_channel | 0.000 | 0.292 | 0.000 | 0.000 | 0.000 |
| s1 | weak_channel | 0.000 | 3.062 | 0.000 | 0.000 | 0.000 |
| s1 | dead_channel | 3.000 | 0.417 | 0.979 | 0.000 | 0.000 |
| s1 | noise | 0.000 | 4.104 | 0.750 | 0.000 | 0.000 |
| s1 | rotation | 0.000 | 0.250 | 0.000 | 0.938 | 1.000 |
| s1 | wrong_gesture | 0.000 | 0.188 | 0.000 | 0.000 | 0.000 |
| s1 | rest_instead | 0.000 | 0.125 | 0.000 | 0.000 | 0.000 |
| s1 | transient | 0.000 | 0.125 | 0.000 | 0.000 | 0.000 |
| s2 | none | 0.000 | 0.062 | 0.000 | 0.000 | 0.000 |
| s2 | gain_global | 0.000 | 0.062 | 0.000 | 0.000 | 0.000 |
| s2 | gain_channel | 0.000 | 0.292 | 0.021 | 0.000 | 0.000 |
| s2 | weak_channel | 0.000 | 2.562 | 0.125 | 0.000 | 0.000 |
| s2 | dead_channel | 3.000 | 0.250 | 0.979 | 0.000 | 0.000 |
| s2 | noise | 0.000 | 4.042 | 0.750 | 0.021 | 0.021 |
| s2 | rotation | 0.000 | 0.125 | 0.000 | 0.750 | 0.812 |
| s2 | wrong_gesture | 0.000 | 0.062 | 0.021 | 0.000 | 0.000 |
| s2 | rest_instead | 0.000 | 0.062 | 0.000 | 0.000 | 0.000 |
| s2 | transient | 0.000 | 0.062 | 0.000 | 0.000 | 0.000 |
| s3 | none | 0.000 | 0.188 | 0.000 | 0.000 | 0.000 |

Rotation: correct confirmed shift in 0.84 of rotation cases; precision of 'confirmed' over all cases 0.96; natural s2/s3 cases: confirmed 0.00, remap committed 0.00 (true rotation there is unknown: GRABMyo does not measure displacement).

## 4. Policies: accuracy, safety and user burden (oracle = best correction slot, upper bound)
| policy | mean_bacc [CI] | residual_loss_vs_day1 | harmful (< static-0.03) | unnecessary_intervention | missed_intervention | within_0.03_of_oracle | seconds | gestures | unnecessary_interruptions | escalations |
|---|---|---|---|---|---|---|---|---|---|---|
| static | 0.453 [0.413, 0.491] | 0.375 | 0.000 | 0.000 | 0.784 | 0.216 | 0.000 | 0.000 | 0.000 | 0.000 |
| always_renorm | 0.645 [0.590, 0.697] | 0.183 | 0.142 | 0.216 | 0.000 | 0.542 | 85.000 | 17.000 | 0.000 | 0.000 |
| v1_supervisor | 0.632 [0.581, 0.678] | 0.196 | 0.005 | 0.024 | 0.333 | 0.503 | 85.000 | 17.000 | 0.000 | 0.000 |
| v2_auto | 0.683 [0.629, 0.733] | 0.145 | 0.005 | 0.024 | 0.245 | 0.607 | 85.000 | 17.000 | 0.000 | 0.000 |
| v2_repeat | 0.687 [0.633, 0.738] | 0.141 | 0.013 | 0.037 | 0.221 | 0.624 | 89.962 | 17.992 | 0.051 | 0.000 |
| v2_verified | 0.741 [0.681, 0.795] | 0.088 | 0.013 | 0.047 | 0.097 | 0.849 | 109.962 | 21.992 | 0.080 | 0.239 |
| recal_prompted | 0.689 [0.625, 0.747] | 0.139 | 0.290 | 0.198 | 0.000 | 0.361 | 85.000 | 17.000 | 0.000 | 0.000 |
Oracle mean bacc 0.760. Seconds = 5 s per requested gesture (routine 17, targeted repeats, probe 4). Escalation (labelled recalibration request) is counted, not simulated.

## 5. Condition by condition (v2_verified)
| base | condition | n | static | renorm | recal | v2_verified | oracle | chosen | escalated |
|---|---|---|---|---|---|---|---|---|---|
| s1 | none | 16 | 0.828 | 0.842 | 0.754 | 0.835 | 0.847 | static:14, renorm:2 | 0.000 |
| s1 | gain_global | 16 | 0.510 | 0.842 | 0.754 | 0.842 | 0.843 | renorm:16 | 0.000 |
| s1 | gain_channel | 48 | 0.281 | 0.842 | 0.754 | 0.835 | 0.844 | renorm:47, static:1 | 0.000 |
| s1 | weak_channel | 48 | 0.433 | 0.842 | 0.754 | 0.817 | 0.846 | renorm:44, static:4 | 0.000 |
| s1 | dead_channel | 48 | 0.351 | 0.376 | 0.746 | 0.830 | 0.838 | renorm_drop:47, static:1 | 0.000 |
| s1 | noise | 48 | 0.127 | 0.599 | 0.768 | 0.794 | 0.841 | renorm_drop:36, renorm:11, static:1 | 0.021 |
| s1 | rotation | 16 | 0.280 | 0.331 | 0.754 | 0.842 | 0.842 | renorm_remap:16 | 0.000 |
| s1 | wrong_gesture | 48 | 0.828 | 0.820 | 0.436 | 0.831 | 0.839 | static:45, renorm:3 | 0.000 |
| s1 | rest_instead | 48 | 0.828 | 0.817 | 0.552 | 0.835 | 0.850 | static:42, renorm:6 | 0.000 |
| s1 | transient | 48 | 0.828 | 0.744 | 0.751 | 0.835 | 0.845 | static:43, renorm:5 | 0.000 |
| s2 | none | 16 | 0.574 | 0.682 | 0.748 | 0.665 | 0.685 | renorm:12, static:4 | 0.375 |
| s2 | gain_global | 16 | 0.298 | 0.682 | 0.748 | 0.682 | 0.682 | renorm:16 | 0.500 |
| s2 | gain_channel | 48 | 0.221 | 0.682 | 0.748 | 0.683 | 0.684 | renorm:47, renorm_drop:1 | 0.500 |
| s2 | weak_channel | 48 | 0.325 | 0.682 | 0.748 | 0.661 | 0.693 | renorm:39, renorm_drop:6, static:3 | 0.500 |
| s2 | dead_channel | 48 | 0.283 | 0.323 | 0.754 | 0.686 | 0.694 | renorm_drop:47, static:1 | 0.500 |
| s2 | noise | 48 | 0.105 | 0.457 | 0.755 | 0.640 | 0.685 | renorm_drop:35, renorm:11, static:1, renorm_drop_remap:1 | 0.458 |
| s2 | rotation | 16 | 0.228 | 0.328 | 0.748 | 0.597 | 0.617 | renorm_remap:13, renorm:2, static:1 | 0.562 |
| s2 | wrong_gesture | 48 | 0.574 | 0.654 | 0.431 | 0.637 | 0.662 | renorm:33, static:14, renorm_drop:1 | 0.458 |
| s2 | rest_instead | 48 | 0.574 | 0.670 | 0.554 | 0.665 | 0.689 | renorm:36, static:12 | 0.375 |
| s2 | transient | 48 | 0.574 | 0.590 | 0.746 | 0.660 | 0.679 | renorm:35, static:13 | 0.375 |
| s3 | none | 16 | 0.490 | 0.624 | 0.761 | 0.591 | 0.646 | static:8, renorm:8 | 0.688 |

## 6. Recovery verification (probe = separate prompted trial, never the evaluation trials)
- rollbacks to static: 7; right in hindsight (static >= renorm on eval): 0.43
- non-default fixes committed (drop/remap): 203; worse than plain renorm by > 0.03 on eval: 0.00
- escalations: 187; warranted (final eval < day1 - 0.1): 0.87
- decision reasons: default: 275, calibration untrusted: 201, untrusted calibration but probe clearly better: 98, renorm_drop (confirmed): 94, renorm_drop (suspected): 79, renorm_remap (confirmed): 20, renorm_remap (suspected): 9, rollback: renorm worse on probe: 7, renorm_drop_remap (suspected): 1

## 7. Hypotheses (criteria fixed in config before the run)
| hypothesis | criterion | estimate | verdict |
|---|---|---|---|
| H1 default renorm is safe on natural re-donning | participant-level CP upper < 0.25; rejected if CP lower >= 0.1 | 1/16 [0.00, 0.30] | UNRESOLVED |
| H2 calibration quality is detectable on new participants | joint AUC >= 0.75 & CI low > 0.6 | 0.931 [0.914, 0.947] | SUPPORTED |
| H3 channel failure diagnosis is reliable | sens >= 0.8, precision >= 0.9, benign false confirm <= 0.05 | 0.43 / 1.00 / 0.00 | REJECTED |
| H4 rotation diagnosis does not fire on natural re-donning | precision >= 0.9 & natural remap <= 0.1 | 0.96 / 0.00 | SUPPORTED |
| H5 verification prevents harmful commits | v2_verified harmful <= 0.05 and <= v2_auto | 0.013 vs 0.005 | REJECTED |
| H6 v2_verified non-inferior to always-renorm | diff CI low > -0.01 | 0.095 [0.084, 0.107] | SUPPORTED |
| H7 burden acceptable | unnecessary interruptions <= 0.1 & extra s <= 30 | 0.08 / 25.0 s | SUPPORTED |

With n = 16 participants these verdicts are exploratory unless n >= 20 and stage = final.