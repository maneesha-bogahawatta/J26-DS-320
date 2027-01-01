# How stable are C3 warnings?

**Decision** — Keep the existing demo experimental. The player is sensitive to the sampling schedule. Do not present 19.23% as a stable estimate of early-warning recall. No new labels, checkpoint changes or test-set tuning were involved.

## Dependence on a training example

The existing retrieval score compares the three closest positive recordings against the three closest negatives. Each training source contributes one prototype. To compute the worst margin after deleting one source, replace the closest positive with the fourth-closest positive. Removing a negative cannot reduce the margin. This tests sensitivity of retrieval alone, holding all learned weights fixed.

A warning with a nonpositive worst margin waits one tick for positive worst margin and appearance above 0.5. The pending proposal expires on a cut or gap over half a second. This exploratory filter operates after the original policy and cannot recover suppressed proposals. Historical margins were reproduced within 1e-6.

| Replay | Timely first alerts / 26 | Premature | Silent | Control alarms / 68 | Alarms/h |
|---|---:|---:|---:|---:|---:|
| Original selective confirmation | 5 | 5 | 16 | 3 | 2.242 |
| Source deletion guard | 2 | 4 | 20 | 2 | 1.495 |
| Guard plus forecast-gated RGB | 3 | 5 | 18 | 2 | 1.495 |

Control exposure was 4,817.05 seconds. The guard lost three timely alerts to prevent one control alarm. The two retained hits were 025 and 010. [Replay](outputs/reference_guard_20261225/summary.csv) and [influence audit](outputs/reference_guard_20261225/audit.csv).

## Changing the start of observation

Fresh CPU decoding, pose, motion and CLIP inference on the same 26 Re-DID sources with the same held-out fold assignments. For the original selective confirmation policy we started decisions at the first eligible sample at or after 200 ms instead of zero. The 15 Hz sampling grid, minimum 400 ms decision spacing and original video timestamps were preserved. Actual offsets depend on video frame rate. This changes the observed inputs. It differs from adding delivery latency to an unchanged alarm.

| Frame clock | Timely | Premature | Late | No pre-contact alarm |
|---|---:|---:|---:|---:|
| Archived original | 5 | 5 | 0 | 16 |
| Shifted | 3 | 5 | 1 | 17 |

Only 005 and 023 were timely under both schedules. Neither of the two hits retained by the source deletion guard on the original schedule was timely under the shifted original policy. This is a descriptive overlap, not a shifted guard evaluation. The 025 demo went silent, 010 was late, 027 went silent and 003 moved from premature to timely. Choosing whichever schedule succeeds per recording would use future labels.

[Independent clock check](outputs/phase_shift_20261225/coverage.csv) verified 2,075 decisions against source FPS and the first eligible video frame at each 15 Hz tick. It required full pre-contact coverage or an earlier first alert. [Paired outcomes](outputs/phase_shift_20261225/events.csv). The shifted run measures frame time only. No shifted control rate or real-time delivery claim. Repeated use of these sources makes this a development sensitivity test.

## Reproduction from Component 03

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.reference_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.sampling_phase
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.phase_check
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_phase_check.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

The shifted replay resumes existing traces. Tests ran in two batches, 297 targeted checks and two additional clock checks, all passed. The command above combines both batches.
