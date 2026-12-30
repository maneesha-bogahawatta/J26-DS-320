# Was the additional warning supported by two visible people?

**The extra frame-time hit remains unverified.** The added ranker warned at 148.0 s in Re-DID 009, 2.667 s before the published boundary. The dashcam view contains cars and distant figures. Neither detector returned an eligible person at the warning time and no participant rectangles were available there. The frame can establish neither intent nor participant identity. This diagnostic was designed after seeing the model results. No parameters were fitted on the evaluation clips.

## Checks

The [saved ranker](UBI_TIMING_INTERVENTION.md) proposed 79 warnings across held recording and control runs. We compared four paired CLIP descriptions of aggressive versus ordinary interactions, each with two text templates. Three positive margins were required. The rising variant also requires the margins to exceed their own same-shot history. The geometric check requires two adjacent observations linked by the existing tracker, with centres at most one mean person height apart in the image. Proximity alone does not establish aggression. These rules only veto proposals after the original cooldown.

We applied YOLO11s-Pose on nine overlapping half-frame crops at the current and preceding tick for all 39 distinct proposals passing the language check. Internal crop-edge truncations were dropped and overlapping boxes suppressed. This changes detector and crop policy together. At least two eligible detections appeared at 9/39 proposals, versus 4/39 with the original full-frame detector. Both methods found a linked nearby pair on just 4/39 proposals. The language check sees a centre crop, while tiled pose covers the full image.

## Results

First warning 1–3 s before the published boundary, 26 development fights. Mean control alarms/h over five repeated passes on the same 68 weak controls, 4,817.05 unique seconds. These are frame-time results. Each row adds a separate gated branch to the frozen experimental player.

| Policy | Timely | Premature | Mean control alarms/h |
|---|---:|---:|---:|
| Player alone | 5/26 | 3 | 1.79 |
| Add original ranker | 6/26 | 7 | 11.51 |
| Require language agreement | 6/26 | 6 | 6.88 |
| Require rising agreement and full-frame linked pair | 5/26 | 3 | 2.09 |
| Require language agreement and tiled linked pair | 5/26 | 3 | 2.54 |

The two-frame tiled check took 2.73 s median and 3.37 s at the 95th percentile on this CPU. In 009 it took 2.614 s. Even a hypothetical acceptance would have left approximately 0.053 s before contact if both frames were processed on demand. This estimate excludes decoding, CLIP, waiting for other work and delivery. No alert was actually issued by this branch on 009.

On three separate but previously examined UCF event prefixes, language agreement accepted all three premature proposals. The tiled linked-pair requirement rejected two. The remaining proposal in Fighting050 was 40.3 s before AI-reviewed onset. None yielded a timely warning. These are event proxies, not verified contacts.

Keep the experimental player unchanged. The increased coverage did not translate into linked participants or a CPU-feasible lead time. Evaluate future changes against sustained evidence from the same people, and explicitly account for moving-camera footage.

[Original checks](outputs/ubi_clock_trial/trial/joint/interaction_gate/results.json) · [Tiled checks](outputs/ubi_clock_trial/trial/joint/interaction_gate/tiles/report.json) · [Timing and boxes](outputs/ubi_clock_trial/trial/joint/interaction_gate/tiles/audit.json) · [UCF checks](outputs/ubi_clock_trial/trial/joint/interaction_gate/tiles/external/results.json)

## Reproduce from Component 03 in PowerShell

Requires prior CPU trial outputs, local video, model weights and pose caches. Tiled replay reuses frame results. The external command records fresh wall times and should use a fresh output directory for a timing repeat. The targeted tests passed 450 cases.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.interaction_prompt_gate
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.proposal_tiles
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.proposal_tile_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.proposal_external
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_single_pass_player.py','tests/test_long_motion_controls.py','tests/test_shifted_recurrence.py','tests/test_paired_tiles.py','tests/test_participant_map.py','tests/test_change_residual.py','tests/test_articulation.py','tests/test_ut_player.py','tests/test_pose_resolution.py','tests/test_solo_pose.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py','tests/test_full_warning_intervention.py','tests/test_caption_bridge.py','tests/test_uca_transport.py','tests/test_uca_motion_witness.py','tests/test_dyad_area.py','tests/test_flow_area.py','tests/test_va30_alignment.py','tests/test_consensus_trial.py','tests/test_peer_warning.py','tests/test_ubi_clock.py','tests/test_interaction_prompt_gate.py']))"
```
