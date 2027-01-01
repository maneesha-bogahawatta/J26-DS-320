# Does close nonviolent movement trigger the frozen warning system?

The 25 additional [Re-DID dancing recordings](https://loki.disi.unitn.it/~ReDID/REDID_small/dancing/vids/) produced **zero warnings over 44 min 56.3 s**. This supports a narrow finding on these videos. The system may simply be insensitive to movement. At zero observed events the one-sided 95% Poisson upper bound is 4.00 alarms/hour, assuming a constant independent rate.

## Method and audit

- Downloaded dancing_005 through dancing_029 from the university. Excluded 001–004 used in prior work. Checked file length, AVI header, hashes against earlier inputs, decoded frame counts and clock continuity. Distinct files may still share scenes.
- Reused the frozen fold 0 actor and forecast heads, policy and monitor from the [UBI validation controls](FAST_CONTROLS_20261223.md). No manual annotation or model change. All warnings count, including repeats after cooldown. This is offline CPU playback without pacing.
- Primary exposure included all 80,889 frames and 6,754 decisions. The three actor candidates occurred at 7.6 s in 014, 11.6 s in 017 and 60.0 s in 026. None passed the person-entry condition. The forecast branch proposed no events. An independent recount of the 25 saved timelines confirmed these totals.
- Secondary analysis used the union of inclusive publisher dance intervals after inference. Recording 023 had 3,481 frames and a published end at frame 6,180. The strict check stopped on this inconsistency. The completion script preserved all raw outputs, excluded 023 from interval calculations and retained it for full-file counts. The remaining 24 videos had 2,338.17 seconds of annotated dancing with no alarms.

## Interpretation

The separate UBI validation run reported three warnings in 2.74 hours. A descriptive combination gives 3/3.49 h or 0.86/h across 35 recordings. The cohorts differ in content and duration. The mix was not prespecified and the pooled rate is not a deployment estimate. The [26 fight replays](FAST_PACED_COHORT_20261223.md) used different held-out folds and yielded four timely and eight premature first warnings. This study did not evaluate V1 or supply new fight contacts. It cannot establish improved recall or distinguish aggression from benign interactions in general.

## Reproduce in Component 03

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.fetch_dance_challenge
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.dance_complete
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_dance_challenge.py','tests/test_fast_controls.py']))"
```

14 targeted tests passed. [Results by recording](outputs/bout_20261223/forecast/dance_challenge/full.csv) · [Summary](outputs/bout_20261223/forecast/dance_challenge/full_summary.json) · [Original plan](outputs/bout_20261223/forecast/dance_challenge/plan.json)
