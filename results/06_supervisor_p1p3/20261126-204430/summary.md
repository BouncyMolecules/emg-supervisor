# 06 Supervisor P1/P3 - 20261126-204430

**EXPLORATORY: n = 5 participants (lopo); CIs from a participant bootstrap with n = 5 are rough. Nothing here is confirmatory.**

Cases: 215. Thresholds: harm d < -0.03, benefit d > 0.03, acceptable >= day1 - 0.1. ABSTAIN -> static decoder.

## 1. Condition by condition (mean bacc; outcome counts; supervisor error rate)
| base | condition | n | static | renorm | stage2 | oracle | supervisor | RESTORES | P1_INSUFFICI | P3_HARMFUL | NO_EFFECT | INTERVENTION | sup_wrong | sup_abstain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1 | none | 5 | 0.853 | 0.852 | 0.852 | 0.862 | 0.853 | 0 | 0 | 1 | 0 | 4 | 0.00 | 0.20 |
| s1 | gain_global | 5 | 0.471 | 0.852 | 0.852 | 0.852 | 0.852 | 5 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| s1 | gain_channel | 15 | 0.311 | 0.852 | 0.653 | 0.852 | 0.852 | 15 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| s1 | dead_channel | 15 | 0.352 | 0.320 | 0.848 | 0.376 | 0.362 | 0 | 4 | 5 | 6 | 0 | 0.00 | 0.67 |
| s1 | noise | 15 | 0.149 | 0.618 | 0.590 | 0.618 | 0.618 | 0 | 15 | 0 | 0 | 0 | 0.00 | 0.00 |
| s1 | rotation | 5 | 0.109 | 0.117 | 0.852 | 0.130 | 0.106 | 0 | 2 | 1 | 2 | 0 | 0.20 | 0.20 |
| s1 | prev_subset | 15 | 0.853 | 0.816 | 0.816 | 0.856 | 0.853 | 0 | 0 | 9 | 0 | 6 | 0.00 | 0.27 |
| s1 | prev_rest_heavy | 15 | 0.853 | 0.754 | 0.610 | 0.856 | 0.853 | 1 | 0 | 13 | 0 | 1 | 0.07 | 0.00 |
| s1 | transient | 15 | 0.853 | 0.803 | 0.803 | 0.853 | 0.853 | 0 | 0 | 12 | 0 | 3 | 0.00 | 0.20 |
| s2 | none | 5 | 0.489 | 0.630 | 0.509 | 0.630 | 0.595 | 1 | 4 | 0 | 0 | 0 | 0.40 | 0.00 |
| s2 | gain_global | 5 | 0.300 | 0.630 | 0.509 | 0.630 | 0.630 | 1 | 4 | 0 | 0 | 0 | 0.00 | 0.00 |
| s2 | gain_channel | 15 | 0.216 | 0.630 | 0.469 | 0.630 | 0.630 | 3 | 12 | 0 | 0 | 0 | 0.00 | 0.00 |
| s2 | dead_channel | 15 | 0.214 | 0.266 | 0.546 | 0.277 | 0.250 | 0 | 9 | 2 | 4 | 0 | 0.13 | 0.40 |
| s2 | noise | 15 | 0.091 | 0.444 | 0.386 | 0.444 | 0.444 | 0 | 15 | 0 | 0 | 0 | 0.00 | 0.00 |
| s2 | rotation | 5 | 0.107 | 0.093 | 0.503 | 0.115 | 0.094 | 0 | 0 | 2 | 3 | 0 | 0.60 | 0.20 |
| s2 | prev_subset | 15 | 0.489 | 0.554 | 0.474 | 0.580 | 0.568 | 1 | 9 | 3 | 2 | 0 | 0.07 | 0.33 |
| s2 | prev_rest_heavy | 15 | 0.489 | 0.508 | 0.332 | 0.554 | 0.502 | 1 | 4 | 10 | 0 | 0 | 0.13 | 0.33 |
| s2 | transient | 15 | 0.489 | 0.552 | 0.503 | 0.572 | 0.552 | 3 | 3 | 4 | 5 | 0 | 0.40 | 0.20 |
| s3 | none | 5 | 0.389 | 0.549 | 0.490 | 0.549 | 0.480 | 0 | 5 | 0 | 0 | 0 | 0.20 | 0.40 |

## 2. Policy comparison (all cases)
| policy | mean_bacc [95% CI] | regret_vs_oracle | false_intervention | missed_intervention | renorm_when_P3 | harmful_decision | abstain | correct_when_acting |
|---|---|---|---|---|---|---|---|---|
| static | 0.437 [0.381, 0.488] | 0.171 | 0.00 | 1.00 | 0.00 | 0.54 | 0.00 | 0.46 |
| always_renorm | 0.583 [0.525, 0.638] | 0.026 | 1.00 | 0.00 | 1.00 | 0.29 | 0.00 | 0.54 |
| conventional | 0.457 [0.398, 0.510] | 0.152 | 0.10 | 0.84 | 0.08 | 0.48 | 0.00 | 0.50 |
| sup_all | 0.596 [0.535, 0.657] | 0.013 | 0.08 | 0.09 | 0.05 | 0.13 | 0.19 | 0.89 |
| sup_signal | 0.548 [0.473, 0.616] | 0.061 | 0.05 | 0.12 | 0.06 | 0.28 | 0.44 | 0.84 |
| sup_decoder | 0.513 [0.459, 0.556] | 0.095 | 0.18 | 0.03 | 0.19 | 0.36 | 0.47 | 0.82 |
| sup_renorm_cmp | 0.573 [0.512, 0.632] | 0.036 | 0.12 | 0.03 | 0.06 | 0.22 | 0.33 | 0.89 |
| oracle | 0.608 [0.552, 0.663] | 0.001 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

Supervisor + stage 2 on P1 flag: mean bacc 0.596 [0.532, 0.657]

## 3. Supervisor confusion matrix (rows: true outcome, cols: decision)
| outcome | optimal | RENORMALISE | DO_NOT_RENORMALISE | ABSTAIN |
|---|---|---|---|---|
| RESTORES | RENORMALISE | 24 | 7 | 0 |
| P1_INSUFFICIENT | RENORMALISE | 68 | 4 | 14 |
| P3_HARMFUL | DO_NOT_RENORMALISE | 3 | 45 | 14 |
| NO_EFFECT | DO_NOT_RENORMALISE | 5 | 8 | 9 |
| INTERVENTION_UNNECESSARY | DO_NOT_RENORMALISE | 0 | 10 | 4 |

## 4. P3 (harm) and P1 (insufficient) detection, out-of-fold
| model | n_P3 | P3_AUC | P3_sens | P3_spec | n_P1/n_RESTORES | P1_AUC (vs RESTORES) | P1_sens | P1_spec (in RESTORES) |
|---|---|---|---|---|---|---|---|---|
| sup_all | 62 | 0.853 [0.772, 0.942] | 0.76 | 0.76 | 86/31 | 0.766 [0.682, 0.979] | 0.86 | 0.58 |
| sup_signal | 62 | 0.785 [0.699, 0.881] | 0.74 | 0.69 | 86/31 | 0.733 [0.669, 0.859] | 0.69 | 0.55 |
| sup_decoder | 62 | 0.721 [0.532, 0.874] | 0.68 | 0.82 | 86/31 | 0.731 [0.613, 0.862] | 0.91 | 0.42 |
| sup_renorm_cmp | 62 | 0.846 [0.746, 0.930] | 0.79 | 0.80 | 86/31 | 0.832 [0.787, 0.937] | 0.85 | 0.65 |

## 5. Single indicators (each alone through the same pipeline) vs combined
| indicator | P3_AUC | gain_AUC | P1_AUC | policy_bacc | abstain |
|---|---|---|---|---|---|
| agree | 0.799 | 0.841 | 0.700 | 0.572 | 0.233 |
| mmd_renorm | 0.754 | 0.786 | 0.503 | 0.498 | 0.674 |
| burst_ratio | 0.736 | 0.690 | 0.665 | 0.477 | 0.595 |
| prev_entropy_renorm | 0.692 | 0.676 | 0.589 | 0.501 | 0.642 |
| prev_entropy_static | 0.665 | 0.786 | 0.707 | 0.519 | 0.609 |
| gain_spread | 0.624 | 0.569 | 0.496 | 0.437 | 0.837 |
| gain_global | 0.619 | 0.521 | 0.326 | 0.437 | 0.851 |
| d_entropy | 0.618 | 0.517 | 0.539 | 0.449 | 0.828 |
| d_conf | 0.612 | 0.513 | 0.556 | 0.442 | 0.860 |
| flip_static | 0.607 | 0.537 | 0.413 | 0.439 | 0.842 |
| corr_change | 0.595 | 0.598 | 0.670 | 0.437 | 0.972 |
| mmd_static | 0.593 | 0.728 | 0.744 | 0.501 | 0.758 |
| conf_static | 0.555 | 0.440 | 0.332 | 0.437 | 0.967 |
| entropy_static | 0.540 | 0.417 | 0.335 | 0.437 | 1.000 |
| d_flip | 0.513 | 0.526 | 0.853 | 0.437 | 1.000 |
| n_bad_ch | 0.467 | 0.524 | 0.410 | 0.437 | 1.000 |
| shift_smd | 0.373 | 0.617 | 0.623 | 0.437 | 1.000 |
Combined (sup_all): P3_AUC 0.853, P1_AUC 0.766, policy_bacc 0.596. Best single indicator is picked on test data, so the comparison favours single indicators.

## 6. Negative controls, transients, prevalence changes (supervisor sup_all)
| base | condition | n | false_intervention | harmful_decision | P3_false_alarm | P1_false_alarm | abstain |
|---|---|---|---|---|---|---|---|
| s1 | none | 5 | 0.000 | 0.000 | 0.750 | 0.000 | 0.200 |
| s1 | prev_subset | 15 | 0.000 | 0.000 | 0.833 | 0.000 | 0.267 |
| s1 | prev_rest_heavy | 15 | 0.000 | 0.067 | 1.000 | 0.000 | 0.000 |
| s1 | transient | 15 | 0.000 | 0.000 | 1.000 | 0.000 | 0.200 |
| s2 | none | 5 | nan | 0.400 | 0.400 | 0.000 | 0.000 |
| s2 | prev_subset | 15 | 0.000 | 0.200 | 0.333 | 0.000 | 0.333 |
| s2 | prev_rest_heavy | 15 | 0.000 | 0.267 | 0.800 | 0.000 | 0.333 |
| s2 | transient | 15 | 0.333 | 0.200 | 0.273 | 0.250 | 0.200 |
| s3 | none | 5 | nan | 0.600 | 0.200 | nan | 0.400 |

## 7. Which true outcomes are observationally indistinguishable without labels? (LOPO AUC)
| pair | n | AUC_all_indicators | indistinguishable |
|---|---|---|---|
| RESTORES vs P1_INSUFFICIENT | 31/86 | 0.647 | no |
| RESTORES vs P3_HARMFUL | 31/62 | 0.758 | no |
| RESTORES vs NO_EFFECT | 31/22 | 0.764 | no |
| RESTORES vs INTERVENTION_UNNECESSARY | 31/14 | 0.903 | no |
| P1_INSUFFICIENT vs P3_HARMFUL | 86/62 | 0.948 | no |
| P1_INSUFFICIENT vs NO_EFFECT | 86/22 | 0.895 | no |
| P1_INSUFFICIENT vs INTERVENTION_UNNECESSARY | 86/14 | 0.991 | no |
| P3_HARMFUL vs NO_EFFECT | 62/22 | 0.871 | no |
| P3_HARMFUL vs INTERVENTION_UNNECESSARY | 62/14 | 0.657 | no |
| NO_EFFECT vs INTERVENTION_UNNECESSARY | 22/14 | 0.961 | no |

## 8. Stage 2 (ring re-map + drop flagged channels + renorm) on true P1 cases
| base | condition | n | renorm | stage2 | remapped | dropped_ch |
|---|---|---|---|---|---|---|
| s1 | dead_channel | 4 | 0.223 | 0.774 | 0.000 | 3.000 |
| s1 | noise | 15 | 0.618 | 0.590 | 0.067 | 0.000 |
| s1 | rotation | 2 | 0.191 | 0.911 | 1.000 | 0.000 |
| s2 | dead_channel | 9 | 0.263 | 0.487 | 0.667 | 3.000 |
| s2 | gain_channel | 12 | 0.625 | 0.485 | 0.667 | 0.000 |
| s2 | gain_global | 4 | 0.625 | 0.474 | 0.500 | 0.000 |
| s2 | noise | 15 | 0.444 | 0.386 | 0.333 | 0.000 |
| s2 | none | 4 | 0.625 | 0.474 | 0.500 | 0.000 |
| s2 | prev_rest_heavy | 4 | 0.458 | 0.422 | 0.250 | 0.000 |
| s2 | prev_subset | 9 | 0.553 | 0.505 | 0.556 | 0.000 |
| s2 | transient | 3 | 0.456 | 0.456 | 0.000 | 0.000 |
| s3 | none | 5 | 0.549 | 0.490 | 0.200 | 0.000 |

## 9. Hypotheses (criteria fixed in config before the run)
| hypothesis | criterion | estimate [95% CI] | verdict |
|---|---|---|---|
| H-P3: harm is detectable before acting | P3 AUC >= 0.7 & CI low > 0.5; rejected if CI high < 0.6 | 0.853 [0.772, 0.942] | SUPPORTED |
| H-P1: insufficiency is detectable (P1 vs RESTORES) | same as H-P3 | 0.766 [0.682, 0.979] | SUPPORTED |
| H-fixed: supervisor beats best fixed policy | diff >= 0.02 & CI low > 0; rejected if CI high < 0 | 0.013 [0.003, 0.019] | UNRESOLVED |
| H-conv: supervisor beats conventional rule | same | 0.139 [0.130, 0.149] | SUPPORTED |
| H-combo: combining indicators beats best single | P3 AUC gain >= 0.05; rejected if < 0 | 0.055 | SUPPORTED |
| H-safe: negative control rarely harmed | harmful-decision rate <= 0.1 | 0.00 | SUPPORTED |
| H-transient: transients do not cause harmful decisions | excess harmful rate vs 'none' <= 0.1 | -0.10 | SUPPORTED |
| H-abstain: abstains acceptably rarely | abstain rate <= 0.3 | 0.19 | SUPPORTED |

Verdicts with n = 5 participants are exploratory signals for the design of the confirmatory run, not findings.