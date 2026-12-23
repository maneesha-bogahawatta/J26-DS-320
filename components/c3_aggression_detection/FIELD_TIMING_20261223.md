# C3 • Full-frame motion and first-contact timing

23 December 2026 · Exploratory CPU comparison

**Decision** — Retain the existing system. Including side motion recovered one timely first alarm relative to the central-field model and reduced control alarms from 35 to 21. The full-field model still emitted 15.69 alarms/hour. It did not improve recall over V1. The one correct warning was also found by the existing fused motion veto.

## Hypothesis and implementation

If participants are missed by pose detection or enter through the sides, opposing local motion might provide useful evidence. At each existing decision time, compare the current image against the image approximately 125 ms earlier. Estimate dense inverse search optical flow on 256 × 144 images, average into a 32 × 18 grid, discard low-texture regions and subtract the dominant affine motion. Reject unsupported fits. Opposing velocities of separated cells give convergence and separation features. Include activity, uncoordinated motion and change relative to up to eight previous decisions within the same scene. These signals can also be caused by unrelated movement. They do not identify people or prove intent.

The center comparison uses the same compensated grid with only its middle 18 columns visible to the classifier. Both versions share motion estimation and camera compensation. This isolates feature extent, not the effect of changing a CLIP crop. Neither requires detection boxes or skeletons. The learned linear heads use the earlier delivery-aware log crossing loss at 100, 200 and 300 ms, five recording-separated folds and a strict threshold above the largest development-negative score. No training recordings were dropped. No new human annotations or locked UBI test data were used.

## Results

Same 26 previously examined Re-DID fight recordings and 68 controls lasting 4,817.05 seconds. The first alarm must arrive 1–3 seconds before published contact. Later alarms cannot rescue an early first alarm. Control alarms use a five-second cooldown. Timing columns are simulations of a constant processing delay.

| Method | Timely at 0 ms | Timely at 200 ms | Recall at 200 ms | Control alarms | Per hour |
|---|---:|---:|---:|---:|---:|
| V1 | 1 | 1 | 3.85% | 1 | 0.75 |
| Earlier fused motion veto | 4 | 3 | 11.54% | 3 | 2.24 |
| Center field | 0 | 0 | 0% | 35 | 26.16 |
| Full field | 1 | 1 | 3.85% | 21 | 15.69 |

- At 200 ms, 120/127 target decisions had usable motion across all 26 positive recordings. On controls 11,868/12,052 decisions were usable. A known H.264 decoder warning recurred during extraction. No clip was removed.
- Full field gave five premature first alarms, 20 silent fights and one timely first alarm. In 25/26 cases the highest timely score did not beat the highest earlier score. Changing a fixed threshold alone cannot recover these events. The remaining 21 control alarms came from seven recordings, including 12 from two UBI recordings.
- The 19 additional short controls gave zero full-field alarms and five center alarms. On three further 80-second controls, full field gave three alarms, all on N_748, while center gave two. These were previously examined control sets, reported separately.

## CPU demonstration

On selected recording 018, fold 4, contact was at 36.552 s. Full field first fired at media time 34.276 s, 0.862 s earlier than the existing fused veto's recorded timestamp. With frame pacing, the console warning arrived at 34.288 s, **2.263 s before contact**. This is one selected example. It excludes model startup, a real camera feed, network transport and operator response.

The unpaced run processed 294 decisions in 6.86 s. All 78 available pre-contact scores matched cached inference exactly. Paced and unpaced runs matched across all 294 timestamps, scores and decisions. Three subsequent alerts occurred after first contact and do not count as predictions. Tests ran concurrently during part of playback after the first warning. Do not deploy this model as a standalone alarm.

132 targeted tests passed. The audit independently reconstructed all alarms from held-out scores. No default model, team component or dashboard changed.

[Metrics](outputs/field_20261223/trial/summary.csv) · [Recount](outputs/field_20261223/trial/audit.csv) · [Paced replay](outputs/field_20261223/paced018/summary.json) · [Additional controls](outputs/field_20261223/additional/results.json)

## Reproduce from the component folder

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.field_cache
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "from src import field_trial,field_audit,field_controls;field_trial.run();field_audit.run();field_controls.run()"
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.field_monitor --video outputs/first_contact_full_v1/redid/pos_018_small.avi --fold 4 --out outputs/field_20261223/paced018_$(Get-Date -Format yyyyMMdd_HHmmss) --pace
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

The next research question is whether early motion can help time a warning when an independent appearance cue is already present. This would require a causal comparison that never looks ahead to a later confirmation. The current results do not establish that benefit.
