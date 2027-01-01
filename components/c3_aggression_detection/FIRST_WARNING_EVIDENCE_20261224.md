# Component 03 | What triggered the first warning?

**Research decision.** Keep selective confirmation as an experimental recorded-video player. Leave the deployed model unchanged. The following tests use existing annotations and CPU inference. No new reviewer decisions were created.

## One reproducible example

[Open the offline replay](outputs/research_alarm/paired_load_025/replay.html) · [Run receipt](outputs/research_alarm/paired_load_025/alarm.json) · [Decision timeline](outputs/research_alarm/paired_load_025/timeline.csv)

Re-DID 025 is a selected success, already used for development evaluation. The fixed fold-0 model saw the 29.60 s frame and issued its console warning at 30.311 s while another CPU study ran. The published contact time was 31.44 s. The **1.129 s** measured lead includes processing delay after player startup. It excludes transport and audio latency. A previous run had 1.695 s lead. Changing CPU load can move a warning outside the target.

The local replay embeds 197 JPEG frames and stops at the publisher boundary. The exported file contains footage and should remain local. The label is joined by video hash after inference. The alarm CLI never receives a contact timestamp. The original decoder and player process a recorded file at playback pace and stop at the first warning. This is a research alert for review. Silence cannot establish safety.

## Proposed research contribution

A practical question is whether an alarm is tied to participant motion or merely coincides with a scene change. The system combines a learned appearance forecast, short-term memory of overlapping people, a motion veto and an extra confirmation step under crowd ambiguity. We tested its timing and sensitivity to person regions. This design is a research hypothesis. Priority over published work has not been established.

[Five-fold measured comparison](V1_PAIRED_DELIVERY_20261224.md) on 26 repeatedly studied Re-DID videos gave 5/26 timely first console warnings for selective confirmation versus 2/26 for V1. The earlier separate 68-control offline replay gave 3 versus 1 alarms over 4,817.05 seconds (2.242 versus 0.747 per hour). The five-fold figure uses held-out models assigned by source. The demo always uses fold 0. Its performance on new recordings is not established by the five-fold result.

### Does the model depend on the participants?

For each successful recording we replayed the entire prefix up to the original first warning. Only the CLIP input changed. We compared inpainting the publisher's participant regions against inpainting masks shifted by half the crop width. Full-frame detections, motion checks and scene boundaries remained on original images. The unmodified branch reproduced all five original first warning frames. These offline masks use future participant identities and are prohibited inputs to deployment.

| Re-DID | Original first warning | Participants hidden | Shifted mask |
|---|---:|---:|---:|
| 025 | 29.600 s | None by cutoff | 29.600 s |
| 010 | 19.600 s | None by cutoff | 19.600 s |
| 005 | 12.828 s | 11.966 s | 11.966 s |
| 027 | 8.552 s | None by cutoff | None by cutoff |
| 023 | 15.414 s | No applicable mask | No applicable mask |

Only 025 and 010 showed a participant-specific loss of the original warning under this intervention. Inpainting can change unrelated features. The shifted area may contain people. On 023 there was no usable labelled region inside the crop before the cutoff. [Intervention traces](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/attribution/results.csv)

### Could this filter false alarms online?

A separate experiment used only detected boxes from the current frame or the preceding 600 ms within a scene. We kept a proposal if hiding detected regions lowered the learned appearance projection relative to both the original and a shifted mask. No publisher identity was used. On 13 cached proposals it kept all five timely first alarms and reduced premature warnings from five to four. **All three control alarms remained.** This adds computer vision work without demonstrated control benefit. The filter is excluded from the demo. [Offline comparison](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/visual_support/summary.csv) · [Per-proposal evidence](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/visual_support/audit.json)

### Could the observed timing be coincidental?

We kept the same ten warned recordings, with one first warning each and 16 silent videos. Placing that warning uniformly among pre-contact ticks gives 0.92 expected timely hits. Restricting it to ticks with recent person evidence gives 1.67. Also matching the original detection count bucket (0, 1, 2, 3+) gives 2.08. The recorded count was five. This descriptive comparison conditions on which videos warned. It ignores temporal correlation and repeated design choices. It cannot establish statistical significance or new-source accuracy.

Nineteen of 26 sources had at least one target tick with recent person evidence. Under a ±0.25 s perturbation of the contact timestamp, five delivered hits remain guaranteed. At ±0.5 s only three do. [Timing references](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/visibility_reference/comparison.csv) · [Per-source timing](outputs/bout_20261223/forecast/watch/union/person_support/overlap/crowd/paced/visibility_reference/sources.csv)

## Fixed-model transfer to UCF-Crime

Both V1 and selective confirmation missed all four eligible anomaly starts. Both produced zero warnings across 20 normal recordings totalling 768.27 seconds. The observed rate was 0/h. With that short exposure the one-sided 95% upper limit under a constant Poisson rate is 14.04/h. Silence on every recording cannot establish operational usefulness.

This is a separate **proxy** endpoint. Published UCF-Crime anomaly starts do not verify physical first contact. We retained the [existing pilot selection](data/ucf_pilot_20261217/pilot.json), which favours smaller normal files. Fighting018 had only 2.67 seconds before onset and was excluded. These files were previously inspected in another pilot. No UCF fitting or threshold selection was performed for this experiment.

The paired CPU run used fixed fold 0 for every recording and compared first warnings by frame time. The audit reproduced the frame grid for all 242 pre-onset and 1,928 control decisions and checked checkpoint identities. All 21 timestamps in the four target windows had recent person evidence. The appearance branch and the forecast confirmation branch both returned zero warnings in those windows. Removing final crowd confirmation did not recover any hits. A future study should focus on learning interaction changes that transfer across cameras and evaluate once on independent timed recordings.

[Plan](outputs/ucf_fixed_transfer_20261224/plan.json) · [Results](outputs/ucf_fixed_transfer_20261224/summary.csv) · [Per-stage counts](outputs/ucf_fixed_transfer_20261224/stages.csv) · [Trace verification](outputs/ucf_fixed_transfer_20261224/verification.json)

## Reproduction

Run in PowerShell from Component 03 with the existing local weights, study caches and dataset archives. The first command performs fresh inference and creates a unique output folder. Add `--sound` to request the Windows notification sound. The measured run had sound disabled. The export command below uses the existing measured folder.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.research_alarm --video outputs/first_contact_full_v1/redid/pos_025_small.avi
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.alarm_replay outputs/research_alarm/paired_load_025
node tests/check_alarm_replay.cjs outputs/research_alarm/paired_load_025/replay.html
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.warning_attribution
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.visibility_placebo
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.visual_support
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ucf_fixed_transfer
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.ucf_fixed_audit
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

249 targeted Python tests passed. The Node check exercises playback logic in a simulated DOM. All 197 JPEG frames decoded at 640 × 360. Physical audio output and browser rendering were not measured.
