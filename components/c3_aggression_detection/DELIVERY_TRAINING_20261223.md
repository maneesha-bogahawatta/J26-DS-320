# C3 • Can training for delivery time recover early warnings?

**Decision** — Keep existing weights. The new classifiers failed to issue a first warning on any of the 26 contact recordings at their development thresholds. Filtering remained useful in a small additional negative-only check. The live early-warning goal remains open.

## Experiment

The [paced monitor](VETO_DELIVERY_20261223.md) measured approximately 153 and 201 ms of delay on two selected warnings. Train with fixed scenarios of 100, 200 and 300 ms and compare to otherwise identical zero-delay training. Model input is frozen CLIP image features projected on ten text contrasts plus a participant direction learned from the fitting recordings' published person regions. Use only backward differences, changes from earlier history and embedding speed. No absolute timestamp, hand-labelled precursor, or future frame enters the classifier.

At each delay, compute the highest score before the target window and within the target window. For a shared random logistic threshold, first crossing within the window has probability max(0, sigmoid(target peak) − sigmoid(earlier peak)). The first objective uses this probability with a ranking penalty. A follow-up uses negative log probability with a tangent extension for small or reversed gaps. Each includes average and worst normal-recording penalties. Each fold uses the maximum score across its development negatives as a strict threshold and a five-second cooldown. This threshold does not guarantee any specific field alarm rate.

The follow-up contrast model uses a training-only participant direction combined with the change between earlier and target CLIP features. A regularized inverse second-moment transform downweights changes frequent in training controls. These follow-ups were chosen after viewing results and remain exploratory.

Five existing recording-separated folds. Per fold, 16 or 17 training fights and 24 training negatives, four development fights and eight development negatives. Only development negatives set the threshold. Each of the 26 previously examined Re-DID recordings appears once in held-out replay. The same 68 controls span 4,817.05 seconds. Checks found no shared recorded source groups across train/development and evaluation within a fold. No UBI locked test or new human annotations were used.

## Paired replay

A timely warning must be the first alarm and arrive 1–3 seconds before published contact. The 200 ms column applies a **simulated** common delay to the first alarm. Actual delivery times, particularly for V-JEPA, may be much longer. Control alarms use the original stream including all triggers before recording end.

| Method | Hits at 0 ms | Hits at 200 ms | Recall at 200 ms | Alarms | Alarms/h |
|---|---:|---:|---:|---:|---:|
| V1 | 1 | 1 | 3.85% | 1 | 0.75 |
| Existing fused motion veto | 4 | 3 | 11.54% | 3 | 2.24 |
| Existing CLIP-only veto | 2 | 2 | 7.69% | 3 | 2.24 |
| Probability, zero-delay training | 0 | 0 | 0% | 1 | 0.75 |
| Probability, delayed training | 0 | 0 | 0% | 5 | 3.74 |
| Log crossing, zero-delay training | 0 | 0 | 0% | 2 | 1.49 |
| Log crossing, delayed training | 0 | 0 | 0% | 2 | 1.49 |
| Participant direction alone | 2 | 2 | 7.69% | 56 | 41.85 |
| Participant plus timing direction | 2 | 2 | 7.69% | 62 | 46.34 |
| Background-whitened direction | 0 | 0 | 0% | 10 | 7.47 |

Delay can move a premature alarm into the accepted window. Equal hit counts across delays need not represent the same recordings. For example, CLIP-only veto loses the borderline 005 hit and gains a formerly premature one at 200 ms.

## Diagnosis

The delayed log-crossing model ranked the target peak above the earlier peak on 51 of 84 fitting appearances across folds, 5 of 20 development appearances and just 4 of 26 held-out recordings at 200 ms. Fitting and development appearances repeat sources. In 22 held-out cases no fixed score threshold could yield a timely first crossing because an earlier score was at least as high. Even the other four would require compatible thresholds. This is evidence against further threshold adjustment on these recordings.

## Additional control checks

The 19 earlier CLIP-only controls (752 s) are separate from the table. Probability and log-crossing delayed models emitted one and two alarms respectively, the whitened model three and the existing CLIP-only veto zero.

The frozen fold-0 models were also checked on three additional 80-second weak UBI validation negatives, one per group. N_433 shares a leakage group with N_356 and was excluded using the existing hash order. Across 240 s, the delayed probability model emitted one alarm, log crossing three, and whitening zero. The existing CLIP branch proposed two alerts on N_748. Person-count change passed one and the motion veto suppressed it. Zero final alerts in four minutes is insufficient to establish the target false-alarm rate. No additional positive data or paired V1 result is claimed here.

## Verification and reproduction

125 tests passed. Recomputed alarms from stored scores and fold thresholds for all four crossing variants. A fresh fit of the probability objective reproduced the complete results JSON byte for byte. Run from the component directory with existing archives and caches. The original probability archive predates the loss switch, so its reproducibility run uses a separate directory. For a clean output tree set the probability output to outputs/delivery_training_20261223 itself to supply the control script's original fold-0 path.

```powershell
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.delivery_train --objective probability --out outputs/delivery_training_20261223/probability
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.delivery_train --out outputs/delivery_training_20261223/crossing
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.delivery_contrast
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.delivery_controls
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_delivery_train.py','tests/test_veto_schedule.py','tests/test_entry_veto.py','tests/test_entry_burst.py','tests/test_entry_memory.py','tests/test_entry_transition.py','tests/test_entry_monitor.py','tests/test_dyad.py','tests/test_interaction_timing.py','tests/test_local_flow.py','tests/test_approach.py','tests/test_actor_transfer.py','tests/test_bus_study.py','tests/test_semantic_pilot.py','tests/test_interval_transfer.py','tests/test_ut_external_results.py']))"
```

[Probability](outputs/delivery_training_20261223/probability/summary.csv) · [Log crossing](outputs/delivery_training_20261223/crossing/summary.csv) · [Whitening](outputs/delivery_training_20261223/contrast/summary.csv) · [Fresh negative replay](outputs/delivery_training_20261223/controls80/result.json)

## Retrospective box coverage

The [center-crop audit](outputs/delivery_training_20261223/crop.csv) used published first-fight participant IDs after scoring only. With 200 ms simulated delay there were 127 decision frames in target windows. At least one participant had a publisher box in 94 frames spanning 23 recordings. Both had boxes in 25 frames across seven recordings. CLIP's square center crop retained at least half the width of both boxes in 21 frames across six recordings, and their full widths in 18. Missing boxes do not establish that people were absent. This counts annotation coverage and geometry, not detection accuracy. The small paired sample limits validation of any explanation that relies on both actors being visible. Run `python -m src.delivery_crop_audit` using the CPU environment above.
