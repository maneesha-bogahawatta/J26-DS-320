# Can training-source agreement identify reliable early warnings?

**Decision** — Keep the existing player. Agreement across refits lowered control alarms but removed three timely warnings. No global agreement threshold met both research targets on this development cohort.

## Training and controls

Relearned both the actor contrast and repeated-bout forecast with one training fight source omitted at a time. All bouts from the omitted source were removed together, including its retrieval prototype. The existing calibration routine ran on each fold's development data. The five full-data refits reproduced the original directions and thresholds. The 84 omission variants used 16 or 17 deletions per fold. No new human labels or locked test data were used.

At a primary proposal, check whether each variant fired an actor or forecast-watch signal at that tick or one tick earlier in the same scene. Require at least two thirds of the variants. This is a veto on stored proposals. Motion, person checks, cooldown and delayed delivery times remain fixed. Votes do not confirm that a participant was aggressive.

| Original frame clock | Existing delayed policy | Omission veto |
|---|---:|---:|
| Timely first warnings | 6/26 (23.08%) | 3/26 (11.54%) |
| Premature | 4 | 2 |
| Silent | 16 | 21 |
| Assigned-control alarms | 3 | 1 |
| Assigned alarms/h | 2.242 | 0.747 |
| Same 68 controls, per-fold counts | 3, 6, 10, 7, 3 | 2, 6, 4, 5, 2 |
| Equal-weight mean alarms/h | 4.33 | 2.840 |

The 4,817.05 seconds are shared across models. This is not five independent sets of footage. The assigned estimate overweights fold 0. See [common-control comparison](COMMON_CONTROLS_20261225.md).

**Why a threshold change cannot solve it.** The fourth-highest timely vote is 11/17. To exceed 13.33% recall on 26 videos, at least four hits must survive. At that cutoff 22 control alarms remain across five replays, averaging 3.29/h. Every less restrictive cutoff retains at least as many alarms. This retrospective diagnostic did not choose a new threshold. Two premature proposals had support from 15/17 and 16/17 variants. Consistency across sources does not guarantee correct timing.

[Proposal votes](outputs/omission_20261225/votes.csv) · [Full replay](outputs/omission_20261225/result.json). All 313 targeted tests passed. No deployment promotion or measured latency claim.

From the component directory with existing caches and local runtime

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.omission_fit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.omission_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_pair_path.py','tests/test_omission_trial.py','tests/test_common_controls.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_phase_player.py','tests/test_reference_guard.py','tests/test_rgb_rescue.py','tests/test_rgb_rescue_gate.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
