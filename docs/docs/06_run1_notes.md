**What's critical:**

1. **It misses the real shift.** On s2 "none" it decides wrong in 40% of cases, and on s3 "none" it's harmful in 60%. Every one of those cases needed renorm, but the supervisor held back or abstained. The most likely reason (inference) is that most of the P3 cases it learned from are our synthetic calibration problems, so it treats a large real shift as suspicious.
2. **It doesn't beat always-renorm** (+0.013, UNRESOLVED). Right now "always renorm with a clean, prompted routine" is the honest default.
3. **The P3 detection is mostly artificial.** Of the 62 P3 cases, 47 come from prevalence or transient conditions. So the AUC of 0.85 mainly shows "it detects bad calibration data", not "it predicts natural harm".
4. **Stage 2 hurts after a real shift.** For s2 none, gain_global and gain_channel, it drops from about 0.63 to 0.47–0.51, because the ring re-mapping triggers wrongly. It only helps when there's actually a dead channel or rotation.
5. **The dead channel is the clearest open gap.** The supervisor abstains on 67% of those cases (s1), even though stage 2 would fix them.

**Rule:** we don't retune any thresholds on these numbers. Any change becomes a new, committed config version, judged on new participants.

**What I'd suggest next (your call):**

- Commit this run as it is.
- Version 2 of the config, fixed before any new run: stage 2 only triggers when a bad channel or rotation is flagged, and synthetic P3 cases are weighted so they don't dominate training.
- Download participants 6–21 (the dev set) and evaluate version 2 on them.