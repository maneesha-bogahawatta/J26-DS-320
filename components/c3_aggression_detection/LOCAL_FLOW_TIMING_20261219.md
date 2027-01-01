# Can local motion filter premature fight warnings?

Component 03 · 19 December 2026 · exploratory CPU experiment

**Finding.** Filtering alerts with motion measured within each recording reduced warnings more than three seconds before contact from 16 to 3. It also lost one of the four timely first warnings. All three false alarms on the main no-fight set remained. Keep V1 unchanged.

## Method

Follow the [approach study](APPROACH_TIMING_20261219.md) with the same five recording-separated folds. A hit requires the first alarm to precede published Re-DID contact by 1–3 seconds. A premature first alarm cannot be rescued by a later alarm. The 26 fight recordings stay in the denominator even when no motion can be measured. The 27 separate controls span 2,697.05 seconds. A second set of 29 UBI validation negatives spans 1,064 seconds. These are previously examined cohorts. The locked UBI test set was excluded.

- Track image points between the current frame and a frame approximately 120 ms earlier. Estimate background motion outside detected people and subtract it. Reject unreliable matches. Measure motion relative to box size, upper and lower body differences, expansion and relative motion between detections. These detections may include bystanders.
- Train motion, visual change and combined scores per fold. Compare standalone alarms with filters on the earlier visibility-rise proposals. Train with a 1.2–3 second target to allow a delivery margin. Evaluate the original 1–3 second endpoint.
- The motion model gave a negative weight to feature availability in all five folds. In a follow-up experiment, remove availability as an input and compare visible target samples only with visible earlier samples from the same training video. Give each recording equal weight. Fit signed and nonnegative versions with a threshold derived from training midpoints. When motion is missing, either suppress the proposal or pass it through. The filter cannot create new proposals.

## Paired results

| Method | Timely first / 26 | Premature first / 26 | Total premature alarms | Main alarms (per hour) | Extra alarms (per hour) |
|---|---:|---:|---:|---:|---:|
| V1 | 1 (3.85%) | 8 | 36 | 0 (0.00) | 1 (3.38) |
| Visibility rise | 4 (15.38%) | 7 | 16 | 3 (4.00) | 5 (16.92) |
| Combined score alone | 0 (0%) | 4 | 4 | 2 (2.67) | 0 (0.00) |
| Combined filter | 3 (11.54%) | 5 | 12 | 3 (4.00) | 5 (16.92) |
| Within-video filter, suppress missing | 3 (11.54%) | 3 | 3 | 3 (4.00) | 4 (13.53) |
| Within-video filter, pass missing | 3 (11.54%) | 3 | 9 | 3 (4.00) | 4 (13.53) |

With suppression, 20 fight recordings received no warning. A simulated 200 ms delivery delay leaves only 2/26 timely. The separate UT-Interaction check gave 0/20 timely activity-start warnings. An activity start is a proxy and cannot establish lead time before contact. No new manual annotations were used.

## What the model learned

On 19 recordings with measurable motion in both intervals, compare a randomly chosen supported target score with a supported earlier score from the same recording. Count ties as half and average equally across recordings. The original motion score ranked the target higher 40.74% of the time. This rose to 56.22% for signed weights and 58.99% for nonnegative weights. The respective 95% descriptive intervals are 27.98–53.95%, 45.13–66.62% and 47.19–70.27%. All include 50%. The bootstrap resampled recordings 50,000 times with frozen predictions. It does not capture refitting or method selection.

This ordering result is a diagnostic. It cannot establish reliable early warning. The next validation needs unseen fight recordings and longer no-fight recordings with similar human interactions and camera conditions. Keep the alert rule frozen before evaluation.

[All methods](outputs/local_flow_20261219/matched/all_models.csv) · [Common observations](outputs/local_flow_20261219/matched/visibility_matched.csv) · [Intervals](outputs/local_flow_20261219/matched/intervals.json) · [Per-recording results](outputs/local_flow_20261219/matched/results.json)

## Reproduction

From the repository root with the existing CPU runtime, videos and approach-study caches. The fit stages require fresh output directories. To replay the saved run, skip extraction and both fit commands.

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
& $py -B -m src.local_flow
& $py -B -m src.local_flow_extra
& $py -B -m src.local_flow_trial fit
& $py -B -m src.local_flow_trial evaluate
& $py -B -m src.local_flow_audit
& $py -B -m src.local_flow_matched fit
& $py -B -m src.local_flow_matched evaluate
& $py -B -m src.local_flow_report
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

60 targeted tests passed in 13.75 seconds. No production model or dashboard changes.
