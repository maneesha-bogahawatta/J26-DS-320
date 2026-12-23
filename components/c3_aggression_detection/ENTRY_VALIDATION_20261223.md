# C3 • First-warning validation | 23 December 2026

Keep V1 unchanged. No method met both development targets of over 13.33% recall and under 2.29 false alarms/hour. This is offline replay using existing models without new manual labels.

## Experiment

Accept an existing V1 or CLIP actor-change warning when the detected person count rises from a median of zero to at least one or from one to two. Compare the last two samples with earlier observations within five seconds, with at least four samples total. Clear history at cuts and gaps over 0.65 s. Apply a five-second cooldown. This tests whether changes in visibility help time warnings. Counts do not establish identity or intent.

Count only the first emitted warning per Re-DID fight, inclusive of 1–3 s before the reference contact. All 26 positives have been used before. Count all emitted warnings across 68 control recordings (4,817.05 seconds). The 56 previous controls include Avenue, dance and UBI validation clips. The 12 additional UBI validation controls are weak negatives, disjoint from prior benchmark manifests by ID, group and content hash, with fold 0 fixed. They add 1,056 seconds and no independent positives. The locked UBI test set was excluded.

| Replay | Timely / 26 | Recall | Control alarms | Per hour | New 12 alarms |
|---|---:|---:|---:|---:|---:|
| V1 | 1 | 3.85% | 1 | 0.75 | 0 |
| V1 with entry | 2 | 7.69% | 0 | 0 | 0 |
| CLIP actor | 3 | 11.54% | 18 | 13.45 | 11 |
| Either with entry | 3 | 11.54% | 3 | 2.24 | 0 |
| Either with count transition (primary) | 4 | 15.38% | 15 | 11.21 | 9 |
| Either with visibility rise | 4 | 15.38% | 19 | 14.20 | 11 |

The primary rule hit 005, 010, 016 and 018 with leads of 1.069, 1.400, 1.433 and 1.414 seconds. It lost V1's 020 hit. Six first warnings were too early and 16 recordings were silent. A simulated 200 ms delay leaves three timely hits. The extra hit over entry alone costs 12 control alarms. Investigate persistent identities during brief detection losses before trying another count rule.

All nine new primary alarms occurred in n_158_0_0_1_0, a 528 s file with an H.264 decode warning. All 31,680 new source frames decoded and all 15,648 sampled images matched the cache on replay. Decoder concealment remains possible. Excluding this file leaves 6 primary alarms in 4,289.05 s (5.04/hour). The cause is unresolved. Zero alarms in the new 12 alone still permits 10.21/hour at a one-sided 95% Poisson upper limit under a constant rate assumption.

The separate V1 entry CPU demo on selected clip 016 took 597.36 s for 121 s of video. The warning at video time 42.4 s preceded contact at 43.833 s, but required 203.39 s of processing. Real-time delivery remains unproven.

## Reproduce from components/c3_aggression_detection with local models and caches

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
0..2 | ForEach-Object { & $py -B -m src.entry_controls $_ }
0..3 | ForEach-Object { & $py -B -m src.entry_challenge $_ }
& $py -B -m src.entry_integrity
& $py -B -m src.entry_independent
& $py -B -m src.entry_transition
Get-Content outputs/entry_20261223/comparison/summary.csv
& $py -B -m src.entry_monitor --video outputs/first_contact_full_v1/redid/pos_016_small.avi --fold 4 --threads 2 --out "outputs/entry_demo_$(Get-Date -Format yyyyMMdd_HHmmss)"
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

95 tests passed. A separate recount from the 94 unique per-recording rows reproduced timely counts and pooled rates for all six methods.

[Protocol](outputs/entry_20261223/actor_protocol.json) · [Warnings](outputs/entry_20261223/comparison/results.json) · [Integrity](outputs/dyad_20261219/controls/integrity.csv) · [CPU demo](outputs/dyad_20261219/monitor/full_016/summary.json)
