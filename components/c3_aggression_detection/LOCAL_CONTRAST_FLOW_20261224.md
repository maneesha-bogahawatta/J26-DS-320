# Does motion near detected people predict the first contact?

**Decision.** Keep the [existing research alarm](FIRST_WARNING_EVIDENCE_20261224.md). The new model recovered two previously missed recordings but caused an earlier false warning on a third. It added 28 alarms on controls when combined with selective confirmation. It is excluded from the demo.

## Method

The detector chooses the strongest visible person and optionally a nearby person of similar scale. Their current location defines a spatial region on up to four recent camera-compensated optical flow fields. Projecting the same region into past fields avoids treating movement of a crop as body motion. This is a query about a location, without any assumption of continuous identity. Missing flow, scene boundaries and observation gaps reset the history.

The features measure motion dispersion, peak speed, upper-region motion, inward and outward flow and changes over time. Local translation is subtracted. An equal-size copy of the sample grid shifts by half a frame width with horizontal wraparound. The primary model subtracts the shifted descriptors from the person-region descriptors. Both regions are also tested separately. The shifted region may contain other people and uses the same person-dependent timing. It is an imperfect spatial control.

Three linear heads per fold were trained on CPU using the existing first-crossing loss, which penalises alarms before the target interval and high scores on negative recordings. The training delays were 100, 200 and 300 ms. The strict maximum on development negatives calibrated each new head. Existing V1 and selective thresholds and weights were unchanged. No new manual labels or locked UBI test recordings were used.

## Re-DID development comparison

Five source folds covered 26 fight recordings. The new branch had 69 usable target ticks across 19 recordings. Training retained 9–11 positive recordings per fold with sufficient target coverage. Evaluation counts every source, including those with no usable evidence. The 68 control recordings include weak negatives and total 4,817.05 seconds. Repeated alarms count after a five-second cooldown. The column for timely warnings uses a simulated 200 ms delay. Frame-clock counts were identical. Delivery latency for the new model was not measured.

| Method | Timely first warning | Premature | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|
| V1 | 1/26 | 8 | 1 | 0.75 |
| Selective confirmation | 5/26 | 5 | 3 | 2.24 |
| Person region alone | 0/26 | 5 | 32 | 23.92 |
| Shifted region alone | 4/26 | 8 | 35 | 26.16 |
| Person minus shifted | 3/26 | 9 | 30 | 22.42 |
| Selective or person minus shifted | 6/26 | 10 | 31 | 23.17 |
| Person minus shifted with visual confirmation | 0/26 | 7 | 6 | 4.48 |
| With two consecutive visual confirmations | 0/26 | 5 | 1 | 0.75 |

The combined model recovered 015 and 021. The early motion alarm at 9.83 s on 023 displaced a timely selective warning at 15.41 s before contact at 18.10 s. The shifted branch alone did better than the person region. The results do not establish that this signal is specific to aggressive movement. All model comparisons here are exploratory after repeated use of these data.

[Five-fold comparison](outputs/field_20261223/focused/summary.csv) · [First-warning records](outputs/field_20261223/focused/events.json) · [Confirmation ablation](outputs/field_20261223/focused/confirmation/summary.csv)

## Fixed fold-0 transfer

We reused the same UCF-Crime test subset, without fitting on UCF. The four eligible boundaries are anomaly segment starts, not independently verified first contact. The motion model had usable input at 19/21 target ticks. It warned at 44.4 s on Fighting003 (start 60.67 s), 1.2 s on Fighting033 (start 19.0 s) and 1.2 s on Fighting047 (start 6.67 s). It was silent on Fighting042. None of the variants produced a timely first warning. Twenty normal recordings totalled 768.27 seconds.

| Method | Control alarms | Alarms/h |
|---|---:|---:|
| V1 or selective, each | 0 | 0.00 |
| Person minus shifted | 10 | 46.86 |
| Visual confirmation | 4 | 18.74 |
| Two consecutive confirmations | 3 | 14.06 |

The short control exposure cannot verify a low population false alarm rate. Future studies should test whether a longer within-camera baseline can distinguish sustained interaction changes from normal startup motion. Independent contact-timed evaluation remains necessary.

[UCF comparison](outputs/field_20261223/focused/ucf/summary.csv) · [UCF per-source results](outputs/field_20261223/focused/ucf/events.json)

## Repeat from Component 03

The archived aligned decision grids and video files are required. Reusing an existing cache checks its input digest, detection counts and timing. The CPU run passed 258 targeted tests.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ucf_motion_bank
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.local_contrast_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.local_contrast_confirm
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ucf_local_transfer
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
