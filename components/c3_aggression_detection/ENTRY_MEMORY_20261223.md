# Spatial memory in first-warning replay

## Decision

Keep V1. The hypothesis that persistent detections would confirm an emerging threat failed on these recordings. A follow-up using rapid changes in detection locations reduced control alarms from 15 to 4 but lost one timely first warning. Neither met both targets. No new manual labels, fitting or changes to production were involved.

## Methods and results

Use the same frozen V1 and CLIP warnings, 26 Re-DID reference contacts and 68 controls (4,817.05 seconds) as [the paired study](ENTRY_VALIDATION_20261223.md). Count only the first warning per fight in the inclusive 1–3 second interval before contact. Count all alarms on controls after the five-second cooldown. All fight recordings were previously examined.

Each proposed warning needs a recent person-count rise. Compare boxes in the two latest samples against earlier boxes within five seconds, reset at cuts or gaps over 650 ms, and use intersection over union of at least 0.30 as spatial overlap. This cannot determine identity. The primary memory rule requires a new location with a match across both recent samples. The exploratory turnover rule requires a new location and fewer than half the larger recent count matched across samples by maximum one-to-one matching.

| Rule | Timely | Recall | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|
| V1 | 1 | 3.85% | 1 | 0.75 |
| Count transition | 4 | 15.38% | 15 | 11.21 |
| New location | 4 | 15.38% | 12 | 8.97 |
| Sustained count with overlap | 1 | 3.85% | 11 | 8.22 |
| Primary memory | 1 | 3.85% | 10 | 7.47 |
| Exploratory turnover | 3 | 11.54% | 4 | 2.99 |

For 010 and 018 the latest detection count fell from one to zero. For 016 there was one detection in each sample without enough overlap. The memory rule missed all three. Turnover retained these but missed 005 where two of four boxes matched. Its first warnings were premature in four fights and absent in 19. Two of its four control alarms came from the previously flagged decoder-warning recording. No exclusion was used.

## Additional controls

Freeze the filter and assess only the CLIP branch on 19 further UBI validation recordings with weak negative labels, ten of 32 seconds and nine of 48 seconds. There were 1,880 samples in 752 seconds. CLIP produced two warnings, count transition retained one and turnover retained zero. Both recent boxes at the retained transition were already present in earlier history. Zero in 752 seconds allows a one-sided 95% Poisson upper limit of 14.34 alarms/hour. This exposure cannot establish the false alarm target. V1 was not run on these 19, so they are excluded from the paired table.

## Checks and reproduction

The reference replay reproduced all 94 previous transition sequences. A separate recount reproduced the six rows and checked 113 distinct recording IDs. All 101 targeted tests passed. Use the existing CPU environment and cached inputs from the paired study in the component directory.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.entry_memory
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.entry_memory_controls
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

[Summary](outputs/entry_20261223/turnover/summary.csv) · [Per-event diagnostics](outputs/entry_20261223/turnover/events.json) · [Additional controls](outputs/entry_20261223/turnover/controls.json)

Further research should test independent motion evidence during detector dropout. Detection turnover alone can reflect occlusion or detector instability. No independent positive result or live lead time has been demonstrated.
