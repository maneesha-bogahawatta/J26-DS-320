# Can localized motion recover a warning when pose tracking fails?

**Development result.** Adding a calibrated motion branch to the contrast model recovered one previously silent recording. First-warning recall rose from 4/26 (15.38%) to 5/26 (19.23%). The mean control rate rose from 1.64 to 2.69/h. Keep the default unchanged.

## Method

A small CNN reads three camera-compensated optical-flow maps. It selects a 12 × 12 region of the 32 × 18 grid from directional disagreement and motion strength across the three observations. It rejects invalid fields, gaps and scene boundaries. Inputs use current and past frames only. This branch runs independently of person detections.

Each of five source-separated folds trained three CPU models with different seeds. Each training fight supplied a bag of eligible observations 1.2–3.2 s before published contact. Earlier prefixes more than 4.2 s before contact and weak normal footage supplied competing bags. Ranking uses the mean of the two largest scores in six draws per bag. Inference averages seeds and horizontal reflections. Publisher boxes were used only for the later coverage audit. No new manual labels or locked test inputs were used.

The first cutoff was the maximum development normal score. The exploratory order check also requires nonpositive scores when the same past flow maps are reversed in order or the current map is repeated three times. The final cutoff also covers 110 additional sections (832 s) drawn from 23 normal training recordings. This does not add independent control hours.

## Matched frame-time evaluation

The first warning must arrive 1–3 s before contact. Premature warnings consume the first opportunity. Controls use a five-second cooldown. Assigned rates use one model per recording. Means and worst rates replay the same 68 controls (4,817.05 seconds) with each model. V1 uses its archived assigned results.

| Policy | Timely | Premature | Late | Silent | Assigned/h | Mean/h | Worst/h |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 1 | 8 | 0 | 17 | 0.75 | — | — |
| Contrast | 4 | 3 | 0 | 19 | 0.75 | 1.64 | 2.99 |
| Motion alone, initial | 1 | 3 | 1 | 21 | 2.99 | 7.17 | 23.92 |
| Contrast + strict order check | 5 | 4 | 1 | 16 | 2.99 | 7.62 | 26.16 |
| Contrast + calibrated strict order | 5 | 3 | 0 | 18 | 2.24 | 2.69 | 3.74 |

The final five folds produced 2, 5, 5, 3 and 3 control alarms respectively. Six of the seven added alarms across folds came from dancing clips. Assigned performance alone would mask the sensitivity to training splits. The 2.29/h goal remains unmet on the mean and worst fold. All comparisons are exploratory on repeatedly examined data. Independent replication and a combined streaming test remain outstanding.

[Initial comparison](outputs/motion_tiles_20261225/summary.csv) · [Temporal checks](outputs/motion_tiles_20261225/order.csv) · [Expanded calibration](outputs/motion_tiles_20261225/background/summary.csv)

## Selected demonstration

The isolated order-check player replayed recording 021. [Audit](outputs/motion_tiles_20261225/demo021/audit.json) matched the nine usable crops and scores across 12 ticks. The console alert at elapsed 4.702 s preceded published contact at 6.897 s by 2.195 s. This player used the original fold-2 cutoff (1.088). Its alert score 2.488 also passed the expanded cutoff (2.438), narrowly. Timing excludes startup. This is one measured demonstration and does not establish cohort delivery performance.

For 021 the crop included at least half of each participant box on all four comparable target ticks. Across all sources, both published boxes were available on only 27 eligible ticks. Motion crops covered both in 10, versus 16 for equal-sized center crops. This [audit](outputs/motion_tiles_20261225/coverage.csv) does not demonstrate better overall localization.

## Reproduce from Component 03

338 targeted tests passed. The standalone demo creates a timestamped folder. The parity command checks the preserved demo021 receipt.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_tiles
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_tile_results
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_tile_order
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_tile_background
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_tile_play --video outputs/first_contact_full_v1/redid/pos_021_small.avi --fold 2
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.motion_tile_parity
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
