# Does motion recurrence reduce false alarms?

The combined experimental player delivered timely warnings on 4/26 Re-DID recordings (15.38%). On the frame clock 5/26 (19.23%) were timely. The separate weak-control replay averaged 1.79 alarms/h, down from 2.69/h. Folds 1 and 2 still exceeded 2.29/h. This is exploratory development evidence. Keep the default unchanged.

## Intervention

Before accepting a calibrated CNN motion warning, compare its three observed flow maps with earlier crops in the same scene. Use observations 1.2–8 seconds old, clear history on scene cuts or time gaps over 0.6 s, and require at least three comparisons. Accept only if the crop energy exceeds its historical 75th percentile and peak cosine similarity of the coarse flow descriptors is below 0.8. This is an empirical novelty filter. It does not establish periodicity or recognise dancing. The contrast branch retains its existing rules. No source IDs or contact times enter the filter.

## Same controls and frame clock

| Policy | Timely /26 | Premature | Control counts by fold | Mean /h | Worst /h |
|---|---:|---:|---|---:|---:|
| Contrast | 4 | 3 | 1, 3, 4, 3, 0 | 1.64 | 2.99 |
| Combined before filter | 5 | 3 | 2, 5, 5, 3, 3 | 2.69 | 3.74 |
| Motion branch filtered | 5 | 3 | 1, 4, 4, 3, 0 | 1.79 | 2.99 |
| Both filtered when history available | 2 | 0 | 0, 1, 1, 1, 0 | 0.45 | 0.75 |

[Control results](outputs/motion_tiles_20261225/recurrence/results.csv) and [filter decisions](outputs/motion_tiles_20261225/recurrence/audit.csv). Each fold uses the same 68 weak controls, 4,817.05 seconds in total. Five repeat evaluations are not independent footage. The motion-only filter suppressed five of six added dancing alarms and one UBI alarm. Assigning one fold per control gives 1 alarm (0.75/h). The common-control mean is more informative about fold variation. These are cached-event results with five-second cooldown. The standalone player stops after its first warning.

## Playback

All 26 recordings were decoded again from the start on CPU with the corresponding held-out model. Startup and model loading are excluded. The clock includes both branches and stops after their combined decision. Sound was disabled. Contact is used externally for evaluation and stopping only. A warning after contact counts as missed. No new manual annotations or locked test data were used.

[Delivery](outputs/motion_tiles_20261225/recurrence/delivery/results.csv) reproduced all 26 first-warning outcomes on the frame clock. [Parity](outputs/motion_tiles_20261225/recurrence/delivery/parity.csv) checked 2,106 pre-contact ticks including 1,865 valid motion scores with zero maximum observed difference. Timely leads were 1.62, 1.69, 1.50 and 2.45 seconds on recordings 025, 005, 021 and 023. Three alerts came too early. Of the 19 misses, 010 triggered at frame time 19.6 s but the combined decision took 22.077 s, after contact at 21 s. Separate [V1 replay](V1_PAIRED_DELIVERY_20261224.md) had 2/26 timely and the [contrast study](CONTRAST_PLAYER_20261225.md) had 4/26. The recovered 021 replaces 010 in delivered hits. No net delivered recall improvement over contrast is established.

The two decoders preserve the archived primary player. A shared decoder and early exit on confirmed alerts merit separate timing tests. Independent replication on unseen, explicitly timed fights and longer normal recordings remains necessary. This implementation is for local research review only.

## PowerShell from Component 03

The demo is a selected example. Add --sound for a Windows notification request. The study command audits existing receipts when present. 342 targeted tests passed.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.recurrence_player --video outputs/first_contact_full_v1/redid/pos_021_small.avi --fold 2
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_recurrence
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.recurrence_delivery
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.recurrence_parity
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
