# Does the order of two movements predict a fight?

The new models responded to temporal order but added no timely warnings. Keep the experimental player. All results below are exploratory. This is a proposed application of signed path area, with no claim of priority.

## Pair experiment

We compared a common geometry and motion baseline with a model adding signed and absolute cross-person path areas. For two channels, accumulate the first channel's displacement from its starting value times the second channel's next change, minus the opposite product. This captures which movement tends to precede another. Pool over anatomical sides after integration and symmetrise over partners. Channels are relative lean, forward reach, hand height and foot position. A channel needs uninterrupted confident observations. A missing channel contributes zero. The path needs 3–5 samples and at least one complete channel per person. Cuts, gaps over 650 ms, ID changes, missing pairs and horizontal order changes restart accumulation. Decisions require two consecutive scores on the same pair. Undetected identity switches remain possible.

The UT-Interaction training set provided 20 recordings with publisher activity starts and rectangles. The existing automatic pair association uses later rectangles for training attribution only. These are proxy targets. The full fit used 167 physical, 111 social, 364 competing and 3,260 quiet pair observations. We fitted source-balanced logistic models. Each scene was also held out while fitting on the other. For 17 recordings with both physical and social samples, mean within-recording ranking rose from 52.07% to 56.22%. Scene 0 changed from 46.40% to 49.20% and scene 1 from 57.11% to 62.46%. This evaluates provisionally associated pairs and cannot measure operational warning recall.

Only 5/26 Re-DID contact windows offered a confirmed score on any pair, potentially bystanders. The cutoff was the peak development normal score. Both variants remained silent.

[Held scenes](outputs/dyad_area_v1/held_scene.json) · [Cross-dataset results](outputs/dyad_area_v1/report.json)

## Detector-free experiment

To address missing tracks, the second trial used opposite halves of the existing strongest local motion region. These regions do not establish identity. The last three flow measurements supply inward, vertical and magnitude features at two heights. A shared neural network scores both region orders and averages them. The magnitude control removes area sign. Both models see mean motion and total variation. Five source folds, two variants and three seeds gave 30 CPU fits. Existing bag sampling targets 1.2–3.2 s before contact. Calibration uses the maximum on development normals and additional training-only normal sections. The direction variant is a post hoc subtraction of the reversed-history score with its own normal calibration.

First alarm 1–3 s before published contact, with 5 s cooldown. Mean rates average five passes over 68 weak controls totalling 4,817.05 unique seconds. The 26 positive development recordings have been studied repeatedly. Video time excludes inference and notification delay. The V1 and player rows reuse archived decisions.

| Policy | Timely / 26 | Premature | Mean alarms/h |
|---|---:|---:|---:|
| V1 | 1 | 8 | 0.75 |
| Experimental player | 5 | 3 | 1.79 |
| Pair with area | 0 | 0 | 0.00 |
| Flow magnitude | 0 | 3 | 3.29 |
| Flow signed | 0 | 4 | 2.84 |
| Direction difference | 0 | 2 | 2.54 |
| Player plus signed | 4 | 6 | 4.48 |
| Player plus direction difference | 5 | 4 | 4.19 |

Flow covered 25/26 windows. In 24 recordings with earlier and target scores, signed target samples outranked earlier samples 53.48% of the time, dropping to 46.34% after reversing the order of three past samples. The magnitude control stayed at 49.99%. The replay reproduced all positive decisions for both trained variants. Reordering leaves vector directions intact and tests sample order only. Neither trained variant crossed threshold in any target window. Only 3/24 recordings per variant had a target peak strictly above every earlier peak. This limits what a fixed threshold can achieve even with complete motion coverage.

[Flow comparison](outputs/dyad_area_v1/flow/report.json) · [Reversal audit](outputs/dyad_area_v1/flow/audit.json) · [Direction comparison](outputs/dyad_area_v1/flow/direction.json)

## Reproduce from Component 03 with existing caches

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.dyad_area_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.flow_area_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.flow_area_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.flow_direction
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_solo_pose.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py','tests/test_full_warning_intervention.py','tests/test_caption_bridge.py','tests/test_uca_transport.py','tests/test_uca_motion_witness.py','tests/test_dyad_area.py','tests/test_flow_area.py']))"
```

429 targeted tests passed, including exchange symmetry, reversal, invalid input, history resets and missing joints. The replay audit and post hoc direction trial were run separately. No changes to default checkpoints, shared dashboard or source labels.
