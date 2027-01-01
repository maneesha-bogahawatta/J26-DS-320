# Warning before a fight resumes

The frozen selective player and V1 each delivered **0 timely warnings in 15 restart gaps across 10 Re-DID recordings**. Neither emitted a warning in the eligible gaps. Two restarts were on previously excluded recordings 011 and 012. Both were misses. This test does not extend the denominator of the [first-contact comparison](V1_PAIRED_DELIVERY_20261224.md).

## Protocol

We merged overlapping publisher fight intervals and required at least five seconds without a labelled fight before counting another start. The gap starts one frame after the previous annotated end. Separation and other interactions can occur in that gap. The primary endpoint is the first console alarm in the gap, delivered 1–3 seconds before the next fight starts. Alerts using frames from the earlier fight cannot count as a success. Neither player received the annotations or a reset signal at the gap boundaries.

Models used the existing held-out fold for each of eight previously studied recordings and fold 0 for the two additional recordings. The frozen selective player ran from the first frame through the full file. V1 ran from the first frame through the last restart deadline. A contact time only controls evaluator termination. No new manual labels, locked UBI test evaluation or retraining. Five of the 15 restarts came from recording 021. Events are correlated, and this is the same dataset as development.

## Failure analysis

- The selective player had 73 source-frame decisions in the inclusive 1–3 s windows. People were detected on 67 ticks. Two or more people appeared on 40 ticks across 11 episodes. These counts do not identify the interacting people.
- Appearance exceeded 0.5 with positive retrieval margin on 26 ticks across 11 windows. Neither the actor trigger nor the confirmed watch fired in any of the windows. Changing only the downstream crowd rule cannot recover an alert from those 73 ticks.
- The target peak exceeded the preceding 3–5 s peak in 10/15 gaps. The mean peak change after averaging within each recording was −0.0033. This gives little support for a general peak-rise rule.
- In V1, only 4/15 restarts had even one target-window source frame processed before contact. CPU backlog limits the interpretation of V1 silence.
- The results motivate a separate test of movement between people already in view. Keep the first-contact and restart endpoints separate. The prior 5/26 first-warning result remains exploratory. No deployment claim is supported.

## Reproduce

Run from Component 03 with the original recordings and existing local CPU checkpoints. Completed runs are rechecked without replacing their timelines.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.restart_challenge
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.restart_diagnostics
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

216 tests passed. [Per-gap results](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/restarts/results.csv) · [Diagnostic counts](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/restarts/diagnostics.csv) · [Frozen evaluation plan](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/restarts/plan.json)
