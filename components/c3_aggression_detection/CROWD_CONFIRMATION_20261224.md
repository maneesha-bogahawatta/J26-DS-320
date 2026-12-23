# Early fight warnings with selective confirmation

**Development result, 24 December 2026.** The CPU player delivered 5 of 26 first warnings within 1–3 seconds before published contact (19.23%). Five recordings warned too early and 16 had no pre-contact warning. All 26 pre-contact first-frame outcomes matched the cached replay. The prior default remains unchanged.

## Proposed contribution

Can ambiguity in person detections determine when to request additional visual evidence? We combine a CLIP appearance forecast, a person-entry check, a brief memory of overlapping detections and a motion veto. More than two people in either of the last two decision frames makes pair selection ambiguous. For such a proposal only, the next decision must still contain a person, a smoothed appearance score above 0.5 and a positive retrieval margin. Otherwise the proposal expires. A scene cut or gap above 0.6 seconds cancels confirmation. The warning timestamp is the new observation time. Previous detections and the current frame are the only inputs. No participant identities are inferred from overlap. This is a proposed research contribution. Priority over other work is unestablished.

## Evidence and ablations

All variants used the same five source folds. The contact target came from Re-DID. No new manual annotations or model fitting were required in this comparison. The approach was developed after inspecting errors on these same recordings. Results are exploratory.

| Method | Frame clock | +200 ms simulation | Measured CPU | Alarms on 68 controls |
|---|---:|---:|---:|---:|
| Archived V1 | 1/26 | 1/26 | Unmeasured | 1 |
| Earlier hybrid | 3/26 | 4/26 | 4/26 | 3 |
| Overlap memory | 4/26 | 5/26 | 3/26 | 3 |
| Confirm every proposal | 5/26 | 4/26 | Unmeasured | 3 |
| Selective confirmation | 5/26 | 5/26 | 5/26 | 3 |

Frame-based hits remain within the target for constant latency from 0 to 400 ms inclusive for five selective confirmations, versus three when confirming everything. This sensitivity check excludes transport delays. The 68 control recordings total 4,817.05 seconds. Selective confirmation gave 2.24 alarms/h versus 0.75 for V1, using cached decisions. It kept the three control alarms and shifted two of their timestamps. It cannot be claimed to reduce V1 false alarms. The previous overlapping-person branch had two additional UBI events, neither involving more than two detected people in its last two ticks. The separate dance replay had no proposals left for this step. These are retrospective checks, not independent deployments.

| Recording | Fold | Contact (s) | Console (s) | Lead (s) |
|---|---:|---:|---:|---:|
| 025 | 0 | 31.440 | 29.745 | 1.695 |
| 010 | 0 | 21.000 | 19.722 | 1.278 |
| 005 | 1 | 14.759 | 12.924 | 1.835 |
| 027 | 1 | 10.345 | 8.679 | 1.666 |
| 023 | 4 | 18.103 | 15.514 | 2.589 |

Only 023 changed from premature to timely on the frame clock versus the overlap method. Its qualifying follow-up at 15.414 s had one person, score 0.560 and margin 0.021. Recording 010 crossed the one-second cutoff because CPU delay changed. Earlier it arrived with 0.958 s lead. The gain of two measured hits cannot both be attributed to the rule. V1’s one hit was 020, which this system missed. Descriptive 95% Wilson interval for 5/26 is 8.51–37.88%, before accounting for repeated selection. New timed recordings and independently measured baseline timing remain necessary.

## Scheduling test

A separate paired microbenchmark on 010, 023 and 025 alternated scheduling order over two repetitions. All 12 traces matched their original decisions. All 40 motion jobs were ready by the motion check on every warning. Precomputing the older half of a possible window reduced median latency from 131 to 124 ms but reused just 80 of 560 speculative jobs. It produced four timely deliveries versus five across six trials per mode. The regular scheduler is retained. These selected trials cannot estimate cohort recall.

## Reproduce from Component 03

Each CPU pass begins after initializing the model and stops at the first console warning or end of the video. Camera and dashboard latency are excluded. The standalone example uses the held-out fold. Existing cohort receipts are checked on repeat runs.

```powershell
$stamp = Get-Date -Format yyyyMMddHHmmss
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.crowd_player --fold 4 --video outputs/first_contact_full_v1/redid/pos_023_small.avi --out "outputs/bout_20261223/demo023_$stamp"
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_benchmark
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.crowd_confirmation
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.crowd_paced
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

198 targeted tests passed. [Measured results](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/results.csv) · [Ablations](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/summary.csv) · [CPU timing pairs](outputs/bout_20261223/forecast/watch/union/person_support/overlap/paced/latency/results.csv)
