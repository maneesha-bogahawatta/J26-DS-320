# Long-duration validation of the combined C3 warning policy

**Zero alarms in 2.741 hours of weakly labelled normal video.** The frozen fold-0 policy was evaluated across ten additional UBI-Fights validation recordings. These sources had previously been used to evaluate an earlier prototype. They are separate from the 68-control comparison, model training and development calibration. No locked test recordings or new annotations were used.

| Measure | Result |
|---|---:|
| Duration | 9,866.667 s |
| Decision ticks | 24,667 |
| Valid local-motion observations | 24,628 (99.84%) |
| Motion observations marked novel | 6,540 |
| Motion observations passing score and temporal checks | 0 |
| Archived actor / watch signals | 18 / 0 |
| Contrast proposals / accepted | 1 / 0 |
| Combined warnings | 0 |
| Observed alarm rate | 0/h |
| One-sided 95% Poisson upper limit | 1.09/h |

[Full tally](outputs/motion_tiles_20261225/recurrence/long_controls/summary.json) · [Coverage by source](outputs/motion_tiles_20261225/recurrence/long_controls/coverage.csv) · [Audit](outputs/motion_tiles_20261225/recurrence/long_controls/audit.json)

## What ran

The evaluator checked source, group, split and checkpoint provenance and decoded the full videos on CPU. It calculated motion crops and recurrence from the frames at every decision. Fold 0 matches the [previous upstream study](FAST_CONTROLS_20261223.md). Its archived raw actor and forecast decisions identify where downstream proposals are possible. The replay recomputed pose around those decisions and RGB features with up to 50 preceding samples and 14 following samples for subsequent decisions. Each decision only sees its prefix. The code checks the smoothing margin near decision boundaries. The resulting offline traces use a five-second cooldown.

Two additional end-to-end runs used the single-pass player without archived upstream signals. The [64 s recording](outputs/motion_tiles_20261225/recurrence/long_controls/full/parity.json) and [528 s recording](outputs/motion_tiles_20261225/recurrence/long_controls/full/candidate.json) matched on all 1,480 ticks, including motion scores, novelty, contrast margins and alerts. The latter included a rejected proposal at 331.6 s. These checks overlap the ten recordings and add no exposure.

## Interpretation

The earlier fast-watch prototype emitted three alarms on these recordings. That comparator is distinct from V1. The new motion branch had zero strict candidates even before recurrence filtering, so the improvement here cannot be attributed to recurrence alone. The labels are inherited, and neither missed fights nor lead time can be measured from these controls.

The upper limit assumes an independent homogeneous Poisson process. The longest video accounted for 51% of exposure. Correlated behaviour and new environments could change the rate substantially. The [common controls](MOTION_RECURRENCE_20261225.md) still yielded 1.79/h mean and 2.99/h worst fold. The [5/26 delivered warnings](SINGLE_PASS_DELIVERY_20261225.md) came from a separate five-fold development evaluation. Do not present these as a single independently validated deployment result.

## PowerShell from Component 03

Completed receipts are checked and reused. 357 targeted tests passed.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.long_motion_controls
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.long_control_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.long_control_check
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.long_control_check --candidate
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
