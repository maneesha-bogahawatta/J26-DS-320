# Learning from visually similar normal activity

**Development finding** — Additional footage from the same normal training recordings helped the contrast model. On the original schedule, it kept 4/26 first warnings and averaged 1.64 control alarms/h across five models. It still lost two timely events compared with the unfiltered delayed policy. A 200 ms shift reduced recall to 2/26. Keep this offline candidate separate from the default player.

## Method

23 UBI training sources previously supplied eight seconds each. The CPU extractor sampled 110 non-overlapping additional sections outside those windows, evenly spread and capped at eight per recording. This added 832 seconds for a total of 1,016 seconds. Each section restarts temporal history. Source identifiers, hashes, locked training membership and known leakage groups were checked against the 68 controls. Normal labels are inherited weak labels.

For each fold and each positive training prototype, find the closest normal motion direction within each training recording. Take the three closest distinct recordings and average their matched directions. Fit a ridge ranking model on the difference between each positive prototype and its matched normal average. Use the midpoint of the mean training projections as the decision boundary. Each recording contributes at most one match per positive. The short-data ablation uses the same objective and cutoff rule.

Replay only gates existing candidate proposals. Motion is computed from up to eight current and past CLIP embeddings within the scene, contrasting the most recent three with the preceding five. A rejected candidate stays silent. An accepted warning keeps the delayed policy's timestamp. This is an offline veto study. It cannot generate new proposals and does not measure console latency.

## Same 26 Re-DID positives and 68 mixed controls

| Policy | Timely | Premature | Assigned alarms/h | Mean alarms/h | Worst alarms/h |
|---|---:|---:|---:|---:|---:|
| Prior delayed | 6/26 | 4 | 2.242 | 4.335 | 7.473 |
| Contrast, original 184 s | 2/26 | 2 | 1.495 | 2.093 | 3.737 |
| Contrast, expanded 1,016 s | 4/26 | 3 | 0.747 | 1.644 | 2.989 |

The assigned comparison uses one model per control. The mean and worst rates use each of five models on the same 4,817.05 seconds. Expanded counts by fold were 1, 3, 4, 3 and 0. Replays do not create independent footage. The expanded method retained 025, 010, 005 and 023. It lost the prior hits 003 and 027. Compared to the short ablation, the two additional successes were 025 and 005. The comparisons are exploratory and were made after substantial development on these recordings.

## Shifted challenge

The same learned heads were applied to archived proposals starting 200 ms later. Motion margins were reproduced to within 0.000001 from raw frames at each proposal. The short and expanded vetoes kept 1/26 and 2/26 respectively, against 3/26 without a veto. Both kept one assigned control alarm (0.747/h). Only the first proposal was available on shifted positive clips. A later replacement after a rejected proposal was not measured. The shifted replay does not establish a five-model mean control rate.

[Original comparison](outputs/normal_sections_20261225/contrast/summary.csv) · [Proposal scores](outputs/normal_sections_20261225/contrast/scores.csv) · [Shifted scores](outputs/normal_sections_20261225/contrast/shift/scores.csv)

## Reproduce from the component folder

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.normal_sections
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.normal_contrast
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.normal_shift
```

317 targeted tests passed. Coverage includes disjoint training windows, source voting, ranking direction and future-frame isolation. The shifted evaluation was exercised directly on saved events.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
