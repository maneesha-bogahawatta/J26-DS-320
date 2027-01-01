# C3 • Can motion bursts identify unreliable fight warnings?

23 December 2026 · CPU study · Development results only

## Finding

The original hypothesis failed. Requiring a sudden increase in image motion rejected all four timely count-transition warnings while retaining 12 of 15 control alarms. The opposite rule, explored **after looking at those outcomes**, retained four hits and three control alarms. This is a candidate for a frozen replication. Keep V1 and operational alerts unchanged.

## What changed

Use the existing V-JEPA V1 and CLIP actor-change warning proposals, plus the existing person-count transition rule. At proposal time only, examine up to five seconds of past video on an 8 Hz grid. Track corners across each image pair with forward/backward checks and subtract the dominant affine transform using the existing local flow module. Count the 22 × 22 pixel cells containing at least two tracks moving over 1.5 pixels in the 352 × 198 image. This measurement is independent of skeletons. The count-transition stage still depends on person detections.

Compare the second highest count in the last eight intervals with the earlier median plus three times the larger of one and 1.4826 times the median absolute deviation. Clear motion history on detected cuts and abstain if fewer than eight earlier or four recent values are valid. Apply a five-second cooldown after acceptance. The new veto rejects a burst. The hypothesis for further study is that abrupt scene activity can confound a person-entry detector. No claim of priority or causation is established.

## Paired offline results

All 26 previously examined Re-DID contacts, with the first emitted warning required 1–3 seconds before contact. The same 68 controls span 4,817.053 s. No new hand labels, fitting or use of the locked UBI test split.

| Rule | Timely first | Recall | Premature first | Alarms on controls | Per hour |
|---|---:|---:|---:|---:|---:|
| V1 | 1 | 3.85% | 8 | 1 | 0.75 |
| Count transition | 4 | 15.38% | 6 | 15 | 11.21 |
| Spatial turnover | 3 | 11.54% | 4 | 4 | 2.99 |
| Require burst with transition | 0 | 0% | 1 | 12 | 8.97 |
| Reject burst with transition, post hoc | 4 | 15.38% | 6 | 3 | 2.24 |

The veto hits were 005 (1.069 s), 010 (1.400 s), 016 (1.433 s) and 018 (1.414 s). Six had premature first warnings and 16 had no warning. A 100 ms delay leaves 3/26. Under the same veto the actor branch alone provides two hits and three alarms, V1 alone provides two different hits and zero alarms. The 19 additional actor-only controls had zero surviving warnings in 752 seconds and are excluded from paired rates.

Three controls triggered alarms. Removing the previously flagged decoder-warning recording raises the rate to 2.52/hour. Across fight footage there were also 13 warnings more than three seconds before contact. Counting those as off-target alongside controls gives 16 in 5,664.37 s (10.17/hour). These are different endpoints. Nine control alarms removed by the veto came from a single clip. Even assuming independent sampling, the descriptive Wilson 95% interval for 4/26 is 6.15–33.53% and the one-sided Poisson 95% upper limit for three alarms is 5.80/hour. Neither accounts for post-selection or clustering.

## Raw-video timing

The demo uses selected clip 010, fold 0, with published contact at 21.0 s. The offline timestamp is 19.6 s. The raw fused pipeline took 37.484 s to issue the warning. The first paced CLIP-only run delivered it at 20.203 s. Four-worker motion processing was subsequently tested on the same clip. Playback pacing schedules each decision on its source time after model loading. Timing excludes model startup, camera acquisition, network and dashboard delivery. All runs are recorded-video simulations without operational notifications.

| Four-worker actor replay | Delivery after start | Lead after processing |
|---|---:|---:|
| [1](outputs/entry_20261223/demo010_threads/summary.json) | 19.984 s | 1.016 s |
| [2](outputs/entry_20261223/demo010_threads2/summary.json) | 19.953 s | 1.047 s |
| [3](outputs/entry_20261223/demo010_threads3/summary.json) | 20.047 s | 0.953 s |

This is one selected recording, with two out of three runs above one second. The faster actor-only branch cannot be assigned the fused recall. The results do not establish reliable real-time performance.

## Verification

111 targeted tests passed, including missing motion, single-frame spikes, camera translation, independent movement, causal frame history, parallel motion equivalence and cooldown. An independent recount reproduced the saved veto times for all 113 rows and the four timely leads. The encoder printed optional dependency and deprecation warnings during fused inference but completed all 83 decisions.

[Paired summary](outputs/entry_20261223/burst_full/veto/summary.csv) · [Decision audit](outputs/entry_20261223/burst_full/veto/decisions.json) · [Motion comparisons](outputs/entry_20261223/burst_full/summary.csv) · [Fused raw run](outputs/entry_20261223/demo010/summary.json)

## PowerShell from components/c3_aggression_detection

Use existing inputs from the spatial memory study. The demo creates a new directory on each execution.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.entry_burst
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.entry_veto
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.veto_monitor --video outputs/first_contact_full_v1/redid/pos_010_small.avi --fold 0 --out "outputs/entry_20261223/demo_$(Get-Date -Format yyyyMMdd_HHmmss)" --actor-only --pace
```

Omit --actor-only to include the slower V-JEPA branch. The monitor writes a timeline and summary and prints research warnings. No dashboard or default checkpoint was changed.

## Next research decision

Freeze the veto and evaluate independent contacts and long controls. Track early off-target alerts separately and include measured delivery delay. Treat the direction reversal as exploratory until replicated.
