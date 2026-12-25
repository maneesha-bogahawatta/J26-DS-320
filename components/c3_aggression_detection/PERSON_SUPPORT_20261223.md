# Can repeated person evidence reduce premature warnings?

On the development replays, requiring detections on two separate decision ticks in the preceding two seconds, including the current tick, suppressed three premature first alerts. It retained the four warning frames associated with timely delivery in the earlier CPU run. This retrospective filter does not add any successful detections and has not been timed during live playback.

## Study design

The same 26 Re-DID recordings and 68 earlier controls were used. The frozen hybrid supplied alerts after its existing cooldown. The candidate filters can suppress these alerts. History is cleared on a scene change or gap longer than 0.6 seconds. Multiple people in one frame count as one observation. Two observations need not be the same person. The filter cannot establish intent, physical interaction or identity continuity.

The primary new model uses kernel similarity to training examples with 1.2–3.2 seconds until published contact. Features summarize apparent height, visibility, pair visibility and height change. Each fitting video contributes a single median reference. The threshold is the median of per-source medians scored with each source excluded from its own reference bank. A separate version allows up to two seconds for new observations, reporting the actual qualifying tick. Neither improved timely recall. The visibility-only comparison is exploratory, selected after examining failure cases.

| Filter | Timely at frame | Timely at +200 ms | Premature at +200 ms | Silent before contact | Earlier control alarms |
|---|---:|---:|---:|---:|---:|
| Frozen hybrid | 3 | 4 | 8 | 14 | 3 |
| Two observation ticks | 3 | 4 | 5 | 17 | 3 |
| Learned typicality | 1 | 2 | 3 | 21 | 3 |
| Learned with fresh evidence within 2 s | 1 | 2 | 6 | 16 | 3 |

Two additional first alerts were late in the deferred variant. The three suppressed premature first alerts on 030, 008 and 002 became misses. The reduction from 8 to 5 is 37.5% fewer premature first alerts on this cohort. The earlier control rate stayed at 2.24/h.

## Raw-frame verification

Recomputed the detector history at all 20 warning ticks across the 26 fight prefixes, earlier controls and additional UBI controls. Cached filter decisions matched all 17 existing study ticks. On the [additional ten weak normal videos](FAST_CONTROLS_20261223.md), the filter suppressed the warning at 1,065.2 s on n_767 and retained both n_764 warnings. The descriptive rate changes from 3 to 2 alarms over 2.741 h (1.095 to 0.730/h). This is a post-hoc comparison on the same videos. The [measured playback](FAST_PACED_COHORT_20261223.md) remains the result for the original system. No default changes or new human annotations.

## Reproduction from Component 03

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.precursor_support
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.support_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

178 targeted tests passed. [Comparison](outputs/bout_20261223/forecast/watch/union/person_support/summary.csv) · [Raw-frame evidence](outputs/bout_20261223/forecast/watch/union/person_support/audit.json)
