# Training with repeated fight intervals and testing first warnings

**Decision** — Keep the existing model. A CPU prototype delivered two timely warnings on selected recordings. Its 2/26 recall falls below the research target. A timer-only diagnostic matched those two hits. The result supports a working demonstration but does not establish an improvement in generalization or a novel detection capability.

## Why the approach changed

[Combining motion and CLIP](outputs/field_20261223/fusion/summary.csv) gave zero timely first warnings and 17 control alarms for the primary joint rule. In 120 usable decisions in the 200 ms adjusted target windows, the full-field score exceeded its existing threshold once, the appearance condition was met 44 times and the two coincided zero times. [Waiting for the other sensor](outputs/field_20261223/fusion/order/summary.csv) for up to 1.2 seconds also gave zero timely warnings. Every decision used only available evidence.

## Training and validation

- Reused the published Re-DID action intervals. Among the 22 sources eligible for fitting across the existing five folds, 51 fight intervals yielded 22 first events and 13 later bouts after at least five seconds without an annotated fight. The later bouts are correlated examples. They never increase the test denominator.
- During fitting, project the pre-event CLIP change onto the direction of visual change during the first second of the annotated fight. Learn a regularized linear mapping with one total vote per recording. Earlier and repeated events from one recording stay in the same partition. Each fold used 16–17 fitting fights and 24–29 training events. Only its own training recordings supplied future examples.
- The deployed research head uses a short buffer of past and current CLIP embeddings. It never sees a contact label, future frame or later fight. Use the maximum development-negative score as threshold and a five-second cooldown. The first comparison used forecast triggers directly.
- The later **exploratory** policy opens a silent watch for up to ten seconds. A subsequent rise in the CLIP participant-change signal with positive retrieval margin emits an alarm at the confirmation time. Both heads use the same image encoder. No independent sensor corroboration is implied. The primary motion confirmation attempt emitted zero warnings. The appearance version was selected after inspecting results.

## Paired development results

26 previously studied first-contact recordings and 68 controls totaling 4,817.05 s. A hit requires the first emitted warning to precede the reference timestamp by 1–3 seconds. The 200 ms delay is simulated uniformly. Control counts use all emitted warnings.

| Method | Timely, no delay | Timely, 200 ms | Recall, 200 ms | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|---:|
| V1 | 1 | 1 | 3.85% | 1 | 0.75 |
| Existing fused veto | 4 | 3 | 11.54% | 3 | 2.24 |
| Pre-event direction only | 0 | 0 | 0% | 15 | 11.21 |
| First-event future target | 0 | 0 | 0% | 6 | 4.48 |
| Repeated-event future target | 0 | 0 | 0% | 1 | 0.75 |
| Watch then appearance | 2 | 2 | 7.69% | 0 | 0 observed |

Five premature first warnings and 19 silent recordings remain. Including those five premature alerts alongside no-fight exposure gives approximately 3.18 off-target alarms/hour over 5,664.37 s. The advertised control rate alone misses this failure. The 19 earlier additional controls (752 s) produced no final alerts. On three fresh weak UBI validation controls (304 s, 760 decisions) there were zero proposals and zero alarms. This short check cannot establish performance on new fights or a true zero false-alarm rate. No locked UBI test data or new human labels were used.

## CPU playback verification

| Selected recording | Silent proposal | Alarm in video | Alarm after processing | Published contact | Delivered lead |
|---|---:|---:|---:|---:|---:|
| [005](outputs/bout_20261223/pace005/summary.json) | 9.828 | 12.828 | 12.902 | 14.759 | 1.857 s |
| [027](outputs/bout_20261223/pace027/summary.json) | 5.552 | 8.552 | 8.620 | 10.345 | 1.725 s |

Both examples are fold 1 and selected after replay. The previous paced actor-veto result on 005 was 0.868 s. The two new demonstrations each gave another alert after first contact. The pacing clock starts after loading, before the recorded decision loop, and excludes camera, network and dashboard transport. All pre-contact scores in the selected runs agreed with replay within 1e-5. This does not establish live CCTV performance.

Both correct confirmations arrived exactly three seconds after the proposal. A post-hoc fixed delay of two or three seconds also produced two timely first alarms in a timing-only check. No timer was deployed. A fair next comparison requires freezing the policy and timer before collecting disjoint events. The maximum current reach of the watch is seven of 26 recordings because the initial proposal is absent in 19.

[Forecast comparison](outputs/bout_20261223/forecast/summary.csv) · [Confirmation comparison](outputs/bout_20261223/forecast/watch/summary.csv) · [Timer audit](outputs/bout_20261223/forecast/watch/audit.json) · [New controls](outputs/bout_20261223/forecast/fresh/summary.json)

## PowerShell

Run from components/c3_aggression_detection with the existing CPU runtime, feature archives and checkpoints. These demonstration commands create separate output directories. They do not activate operational alarms.

```powershell
$stamp = Get-Date -Format yyyyMMdd_HHmmss
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_monitor --video outputs/first_contact_full_v1/redid/pos_027_small.avi --fold 1 --out outputs/bout_20261223/demo027_$stamp --pace
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_monitor --video outputs/first_contact_full_v1/redid/pos_005_small.avi --fold 1 --out outputs/bout_20261223/demo005_$stamp --pace
```

140 targeted tests passed. To reproduce the archived experiments with their original output paths, the full clip replay archives must be present for the audit.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.field_fusion
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.field_order
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_cache
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_forecast
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_watch
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_controls
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.bout_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
