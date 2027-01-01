# Can a second warning path recover silent fights?

No timely warnings were recovered. Keep the experimental contrast player unchanged. This is exploratory frame-time evaluation using the same five source folds and 26 Re-DID recordings. The 68 weak controls cover 4,817 seconds per fold. No new human labels were added.

## Why the 16 recordings stayed silent

[Window audit](outputs/normal_sections_20261225/contrast/transition/silent.csv) counts recordings with at least one qualifying tick 1–3 seconds before first contact. Ten had a person detection, seven had two or more people together, ten had appearance above 0.5 and a positive motion margin at the same tick. Zero generated an actor warning or forecast watch alert within the window. Changing the final filter alone cannot recover these clips from the saved proposals. A person detection does not establish identity or involvement.

## Intervention

The new CPU ranker compares two recent RGB embeddings with two preceding and up to four older embeddings. It learns one contrast per training fight between its 1.2–3.2 s pre-contact mean and a mix of its earlier prefix and three high-scoring normal sources. Four rounds refresh the difficult negatives. It requires two successive high scores within one scene. All 16 silent recordings contained eligible ticks. The maximum normal training/development cutoff silenced the model entirely. A second run used the 90th percentile of per-source normal peaks plus concurrent positive matched motion. Neither experiment used locked test videos.

| First alarm policy | Timely | Premature | Silent | Mean control alarms/h | Worst fold |
|---|---:|---:|---:|---:|---:|
| Existing contrast | 4 | 3 | 19 | 1.64 | 2.99 |
| Strict transition | 0 | 0 | 26 | 0 | 0 |
| Revised transition | 0 | 1 | 25 | 1.05 | 2.24 |
| Contrast plus revised | 4 | 4 | 18 | 2.69 | 4.48 |

Merging the first shifted proposal with the original schedule gave 4 timely and 4 premature warnings. Assigned-model control alarms rose from 1 to 2 (0.75 to 1.49/h). Shifted traces cover assigned models only. Rejected first proposals may conceal later opportunities. This comparison cannot establish all-fold rates. Full results are in [strict](outputs/normal_sections_20261225/contrast/transition/summary.csv) and [agreement](outputs/normal_sections_20261225/contrast/transition/agreement/summary.csv).

Next investigate local motion outside detected boxes using a training-only scene background estimate and moving-region crops. Require a matched comparison on identical controls and a separate timing check before promoting any model.

## Reproduction from Component 03

331 targeted tests passed.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.transition_rescue
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.transition_agreement
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.transition_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_normal_contrast.py','tests/test_contrast_player.py','tests/test_transition_rescue.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
