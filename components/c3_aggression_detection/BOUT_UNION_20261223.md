# Component 03 | CPU warning delivery, 23 December 2026

The 15.38% result depends on assumed latency. The CPU replay does not establish that recall. Keep the default checkpoint unchanged.

## Paired exploratory replay

See [forecast training and source grouping](BOUT_FORECAST_20261223.md). We reused five folds and 26 previously studied Re-DID videos with published contact times. The first warning alone counts, including both endpoints of the 1–3 second window. We counted all alarms on 68 separate control recordings (4,817.05 seconds). One decoder warning in the existing control archive limits confidence in exposure. No manual labels were added.

| Method | Frame clock | Simulated 200 ms | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|
| V1 | 1/26 | 1/26 | 1 | 0.747 |
| Forecast watch | 2/26 | 2/26 | 0 | 0 |
| Prespecified guarded fusion | 3/26 | 3/26 | 3 | 2.242 |
| Exploratory fast watch | 3/26 | 4/26 | 3 | 2.242 |

Fast watch shares one CLIP encoding across the forecast and actor branches. It accepts the first appearance confirmation after a forecast or the first qualifying person-entry warning after the motion veto. A shared five-second cooldown prevents duplicate emissions. Only the entry branch applies the veto. At 200 ms, eight other recordings warned prematurely and fourteen remained silent. Including all nine premature alarms in the pre-window exposure gives 7.63 off-target alarms/h. The control-only rate excludes these. The 19 additional weak controls had zero fast-watch alarms.

## Recorded playback on CPU

Selected all four simulated fast-watch hits for timing. The measured clock starts before decoding after startup and includes warning output. The monitor stops at its first warning. Camera transport and dashboard delay are excluded. Two borderline recordings received two additional trials each.

| Recording | Fold | Frame lead (s) | Delivered lead (s), in run order |
|---|---:|---:|---|
| 005 | 1 | 1.931 | 1.745 |
| 010 | 0 | 1.400 | 0.837, 0.920, 1.099 |
| 023 | 4 | 3.138 | 2.654, 2.698, 2.643 |
| 027 | 1 | 1.793 | 1.616 |

All eight first warning frames matched the archived replay. Delay pushed 023 into the window and 010 out of it twice. Do not select the best run. A constant delay would have to lie between approximately 138 and 400 ms to retain both. Never delay warnings artificially. These selected trials cannot estimate population recall. Frozen evaluation on unseen sources with measured delivery and longer controls is still needed.

## Reproduction

Run from components/c3_aggression_detection with the existing archives. The audit reads the saved paced trials. For a new replay use a fresh output path. The targeted suite passed 147 tests.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_delivery
$stamp = Get-Date -Format yyyyMMddHHmmss
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.veto_monitor --actor-only --fast-watch --pace --ahead --first-only --fold 0 --video outputs/first_contact_full_v1/redid/pos_010_small.avi --out "outputs/bout_20261223/replay010_$stamp"
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
