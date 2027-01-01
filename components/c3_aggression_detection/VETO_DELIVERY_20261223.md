# CPU warning delivery • 23 December 2026

## Experiment

Can a person-entry warning with the motion veto arrive 1–3 seconds before first contact on a CPU? The previous [motion veto](MOTION_VETO_20261223.md) replay showed a difference between score time and delivery. This follow-up tests the faster CLIP actor branch only on both previously known actor-only hits. Positive selection is intentional for latency profiling. These recordings cannot provide a new recall estimate.

The optional --ahead mode processes CLIP and person detection concurrently. The confirmation policy usually requires multiple threshold crossings. When its current history allows an upcoming alarm, the scheduler prepares image-motion pairs using frames already received. Future pairs remain unscheduled until both images have arrived. A wrong scheduling guess reverts to computation on demand. Actual decision timestamps select all motion pairs, scene resets and the motion veto remain in force. The --pace option waits for each frame timestamp in this mode. No model or alert threshold was changed.

## Results

The elapsed clock starts after initialization, before video decoding. Reported delivery is the time after console warning output. Positive lead equals the published contact timestamp minus elapsed time. This simulation excludes camera transport, dashboard and human response time. The earlier version paced decisions. The new mode also paces intermediate frame processing. System load and timing precision can vary between runs.

| Selected recording | Contact | Warning frame time | Elapsed at warning | Delivery lead | Meets 1–3 s |
|---|---:|---:|---:|---:|---|
| 010, fold 0 | 21.000 | 19.600 | 19.753 | 1.247 | Yes |
| 005, fold 1 | 14.759 | 13.690 | 13.891 | 0.868 | No |

- On 010, preparing every window caused 4.108 s of lateness after contact. The first scheduling hint gave 1.204 s lead. The final hint prepared one window in 83 decisions. Prior on-demand lead was 0.953–1.047 s across three trials.
- On 005, the initial hint gave 0.914 s lead. The final hint prepared two windows in 133 decisions and the lead fell to 0.868 s. Only 69 ms of computation fits between this proposal and the one-second cutoff. Actual delay was 201 ms. A faster decision path or an earlier proposal is needed.
- [Timeline audit](outputs/entry_20261223/paced/delivery.csv) checked all 83 + 133 final decision rows against the earlier 010 on-demand and 005 first-hint runs. Frame, timestamp, proposal, transition, burst and warning fields agreed. Both clips emitted one warning each. The single final run per clip is insufficient to establish repeatability.
- The 95th percentile delivery lag across decisions was 144 ms on 010 and 134 ms on 005. The warning lag itself matters for the endpoint.
- 118 relevant tests passed, including six sample rates, cache boundedness, unavailable future frames, onset confirmation and scheduling fallback.

## Control

The [control plan](outputs/entry_20261223/paced/control_plan.json) selected the first eligible 80 s UBI validation recording in fixed hash order after excluding previously used records and training/development groups. This is a weak negative and only a short check of the actor branch.

[Recording n_223](outputs/entry_20261223/paced/n_223_0_0_1_0/summary.json) produced zero proposals and zero alarms across 200 decisions. This does not measure suppression effectiveness or demonstrate the false-alarm target. No locked test files were evaluated.

## PowerShell

From components/c3_aggression_detection with the local CPU runtime and existing model files, run the following. Choose new output directories for subsequent runs.

```powershell
$stamp = Get-Date -Format yyyyMMdd_HHmmss
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.veto_monitor --video outputs/first_contact_full_v1/redid/pos_010_small.avi --fold 0 --out outputs/entry_20261223/paced/010_$stamp --actor-only --pace --ahead
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.veto_monitor --video outputs/first_contact_full_v1/redid/pos_005_small.avi --fold 1 --out outputs/entry_20261223/paced/005_$stamp --actor-only --pace --ahead
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

The audit command `python -m src.veto_delivery` reads the original fixed run directories in the CPU environment. The experiment is research-only. No independent contact set, operational dashboard latency or fused-model live recall was established. The next model experiment should reserve time for delivery during training and use a frozen time-to-contact endpoint on held-out sources.
