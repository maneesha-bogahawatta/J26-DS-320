# Do early warnings transfer beyond Re-DID?

**The experimental player gave no warning before any of 20 UT activity starts.** Archived V1 was also silent. The new pose classifier failed to add timely warnings on Re-DID. Keep both changes offline.

## External replay

[UT-Interaction](https://cvrc.ece.utexas.edu/SDHA2010/Human_Interaction.html) provides activity intervals and rectangles. We used the first kick, punch or push start in each full sequence. Activity start can precede physical contact. This is a proxy transfer study using footage already examined by other C3 experiments. No independently verified first-contact cohort was found locally.

We used the frozen fold-0 single-pass player, original weights, pacing and console-only output. The evaluator stopped before onset and checked all decision timestamps. V1 comes from the earlier matched comparison. Three CAVIAR walking clips provided 121.8 seconds of controls. Both systems had zero observed alarms there. Two minutes cannot establish a low hourly rate.

- 1,779 decisions across 23 files. Of 105 decisions sampled 1–3 seconds before activity, 78 also completed in that interval. 18/20 recordings had at least one such opportunity. Median of the 20 per-recording median delays was 172 ms.
- Motion was measured at all 105 target ticks. 26 passed the novelty check, zero exceeded the score threshold and zero reached contrast margin evaluation. The failure persists on frame time.
- Other labelled activities overlapped 41 target ticks in 11 recordings. This is scene-level overlap. The same people need not have participated.
- Neither V1 nor the experimental player produced a timely first warning (0/20). The Re-DID result does not generalise to this activity-start proxy.

## Separate CPU training experiment

We reused the existing pair tracker, automatic UT actor assignment and frozen interaction head. A new physical-versus-social classifier adds opponent-relative torso lean, elbow and knee bend, hand height, forward hand and foot position, knee lift and their same-side changes. It pools across sides, then combines the maximum and absolute difference across people. Unobserved components use training means. Pose features require confidence of at least 0.4 and temporal differences require consecutive observations of the same track within a shot. Track switches still pose a risk.

Train on one UT setting and evaluate on the other, then reverse. The original conditional classifier ranked a physical sample above a social one 48.85% of the time versus 45.37% with the new pose features, averaging the 17 recordings containing both types of linked samples. Neither produced timely first alarms across all 20 recordings. Four original and five augmented alarms were premature. The pose study uses UT for fitting separately from the frozen player replay.

We then trained on both settings, calibrated with each existing development fold and evaluated the 26 Re-DID recordings and 68 weak controls (4,817.05 unique seconds). The mean rate averages five replays of those controls. All results here use frame timestamps.

| Policy | Timely first alarms | Premature | Assigned alarms/h | Mean alarms/h |
|---|---:|---:|---:|---:|
| Existing experimental player policy | 5/26 | 3 | 0.75 | 1.79 |
| Original pair classifier | 0/26 | 0 | 1.49 | 1.49 |
| Augmented pair classifier | 0/26 | 0 | 0.75 | 0.75 |
| Existing plus augmented | 5/26 | 3 | 1.49 | 2.54 |

No new manual labels, locked test access, threshold changes to the player or deployment changes. Repeated development results cannot establish independent effectiveness. Further work should check whether actors are visible and whether comparable physical and social encounters are distinguishable before activity starts. A lower threshold alone risks more premature warnings.

## Reproduction

From the component directory with existing media and caches. The player validates completed receipts on rerun. The targeted suite passed 391 tests including eight new cases. The per-recording outcomes and transfer events are under outputs/ut_player_20261226 and outputs/articulation_20261226 respectively.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ut_player_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ut_player_report
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.articulation_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.articulation_transfer
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
