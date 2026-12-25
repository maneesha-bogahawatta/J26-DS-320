# Can sound give advance notice of a fight?

25 December 2026 · C3 CPU research only

**Decision** — Keep the visual prototype unchanged. The audio experiment failed to warn. No manual annotations were added. Neither dataset measures verified physical first contact here.

## Matched XD-Violence replay

The [XD-Violence](https://roc-ng.github.io/XD-Violence/) evaluation subset contains 22 single B1 prefixes and 22 distinct matched normal sources. Each control was trimmed to the same observation length as its partner. The boundary is the published anomaly segment start. These sources have been explored before. No fitting or threshold selection used XD.

|Policy|Timely first warnings|Premature / late / silent|Control alarms per 579.71 s|
|---|---:|---:|---:|
|Selective visual|0/22|0 / 0 / 22|0|
|Motion with warm-up|0/22|8 / 1 / 13|20 (124.20/h)|
|Motion requiring sound|0/22|0 / 0 / 22|0|

The fixed [YAMNet ONNX](https://huggingface.co/mydubber-org/yamnet-onnx) screen processed 2,502 of 2,634 ticks. Each used 975 ms ending 125 ms before the decision, with a decoder availability check. No contextual shout, scream or yell reached 0.35. The raw target peak exceeded the matched normal peak in 15/22 pairs and the earlier peak in 13/22 events (one tie). Maximum raw target score was 0.0186. Silence of the combined policy provides no evidence of useful discrimination.

## Learning changes in sound from local VSD.xlsx

Sheet 1 gives 105 angry segments from 21 parent recordings and four long no-violence WAVs. Exclude full parent WAVs. Use only the first labelled sound event per segment. 51 clips lack four complete seconds strictly before onset, including angry_093 with a duration discrepancy. Of 54 scored clips, angry_102 has only a late decision at 4 s before an onset at 4.959 s. **53 have a 1–3 s opportunity.**

Fixed four-fold evaluation by parent ID modulo four, with one separate control per fold. Each second uses its last 975 ms of mono audio after downsampling. Features combine the latest two normalized YAMNet embeddings averaged together with the change from the preceding two seconds. Ridge ranking fits contrasts of 1–3 s vs >3–7 s before onset, averaged by training parent. The trigger must exceed the maximum on the other three controls. Ten-second cooldown. Only the first alarm determines timing. Timestamps exclude CPU latency.

- 0/53 timely, 0/54 including the late-only clip. All positive clips silent. Only 23/47 held-out paired contrasts were positive.
- Four alarms over 18,096 scored control seconds (0.796/h), all on noviolence_01.
- Retrospective bound for this exact score and cooldown only. Any threshold firing on even one target tick must also admit at least 14, 128, 302 or 30 control alarms in the respective fold. Adding crossings cannot reduce the greedy fixed-cooldown count. Even the smallest count over all exposure is 2.79/h, above 2.29/h. Lowering thresholds alone cannot meet both goals on this sample. No diagnostic cutoff was saved or applied.
- Frozen mean of four fits on XD yielded 0/22 and zero control alarms over 480 scored seconds at 1 Hz. Different warm-up and exposure from the visual replay. The strongest four-second embedding match across datasets was digital silence on both sides (xd_588aaa9ae0bb380a and noviolence_02, peak absolute amplitude zero). This screen cannot guarantee independent provenance.

No V1 comparison is inferred across populations. No audio policy was deployed. A future test needs synchronized physical-contact times and representative sound. Treat absent or silent audio as unavailable evidence.

## Reproduction

From components/c3_aggression_detection with local datasets, model, PyAV and ONNX runtime already provisioned. Outputs are immutable under outputs/xd_pair_20261225 and outputs/vsd_prefix_20261225. Use a clean output copy for recomputation.

```powershell
$env:OPENBLAS_NUM_THREADS='2'
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.xd_fixed_pair
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.xd_sound_trial
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.xd_audio_timing
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.vsd_prefix
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.vsd_rank
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.vsd_bound
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.vsd_transfer
```

282 targeted tests passed, including five VSD checks. Transfer and bound scripts were exercised directly on saved data.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fast_paced_cohort.py','tests/test_crowd_confirmation.py','tests/test_motion_warm.py','tests/test_posture_bag.py','tests/test_vsd_rank.py','tests/test_xd_fixed_pair.py','tests/test_xd_sound_trial.py','tests/test_scene_surprise.py','tests/test_local_contrast_flow.py','tests/test_alarm_evidence.py','tests/test_c3_alarm_study.py','tests/test_ucf_fixed_transfer.py','tests/test_pair_rank.py','tests/test_pair_persistence.py','tests/test_restart_diagnostics.py','tests/test_restart_challenge.py','tests/test_v1_delivery_pair.py','tests/test_overlap_memory.py','tests/test_dance_challenge.py','tests/test_precursor_support.py','tests/test_fast_controls.py','tests/test_bout_union.py','tests/test_bout_fusion.py','tests/test_field_trial.py','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```
