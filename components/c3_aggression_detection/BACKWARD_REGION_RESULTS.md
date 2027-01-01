# Can later participant boxes teach an earlier warning?

**Keep Motion Guard.** Offline tracking improved the count of held windows where the predicted crop covered both annotated participants. One additional first alarm arrived inside the target interval, at an unacceptable cost in control alarms. This is an exploratory training experiment, not a validation of live early prediction.

## Spatial supervision without new human labels

Used the existing [Re-DID action archive](https://loki.disi.unitn.it/~ReDID/REDID_small/fights/actions_bboxes.zip) to identify the two IDs at the first published fight frame. For each, start from the earliest available publisher box in the last second strictly before that frame. Track original corners backwards using pyramidal Lucas–Kanade flow with a reverse check. Stop at scene cuts, excessive spread, loss of point support or a centre outside the image. No contact or later frame is decoded. This step uses privileged later information for training only. It is never available at inference.

On the union of training sources, estimates could be checked against 88 earlier boxes across 18 recordings. The tracker never received those earlier boxes as inputs. Median intersection over union was 0.858 versus 0.806 for holding the seed rectangle fixed. At 0.5 IoU, 77/88 passed versus 66/88. These figures condition on successful tracking and available annotations. They cannot establish identity or accuracy for genuinely unlabelled instances.

The separate provisional file adds 67 proposed regions at 53 decision ticks across 15 recordings. It does not edit the original boxes or contact labels. Each proposed rectangle receives half the auxiliary loss weight of a publisher rectangle. Each of the 15 CPU fits (five source-held folds, three seeds) uses only that fold's training proposals. The held model sees the same three causal motion fields as the existing participant CNN. It sees neither participant IDs nor the future boxes.

## Held localisation

A crop succeeds if it covers at least half of each available publisher rectangle. Only publisher rectangles enter this evaluation. Counts are repeated ticks, not independent people or events.

| Available boxes | Original participant model | With provisional supervision |
|---|---:|---:|
| One | 34/66 | 33/66 |
| Both | 10/27 | 12/27 |
| Both, mean per recording | 33.57% | 35.71% |

Mean within-recording temporal ranking slipped from 0.465 to 0.460. The small localisation difference does not demonstrate a general gain.

## First alarm comparison

Re-DID development cohort, 26 fights. Timely means the first warning falls 1–3 s before the published boundary by video time. Each fold replays the same 68 weak controls, 4,817.05 unique seconds. Rates are the five-pass mean, excluding premature alarms on fight recordings. The V1 row uses the [existing paired replay](BALANCED_PAIR_RESULTS.md).

| Policy | Timely | Premature | Mean alarms/h |
|---|---:|---:|---:|
| V1 | 1/26 | 8 | 0.75 |
| Motion Guard | 5/26 | 3 | 1.79 |
| Original participant CNN | 0/26 | 6 | 8.22 |
| New CNN | 1/26 | 7 | 15.10 |
| New CNN after motion checks | 1/26 | 6 | 6.43 |
| Motion Guard plus checked CNN | 6/26 | 7 | 8.22 |
| Combined with normal calibration | 5/26 | 6 | 4.04 |
| Combined with strict calibration | 5/26 | 3 | 2.24 |

The added hit was recording 006 at 2.103 s lead. The post-hoc checks compare the highest-scoring region to past motion and reject scores that remain positive on reversed or repeated flow. Normal calibration raises each cutoff to at least the highest training normal score. Strict calibration also includes training moments more than 4.2 s before fighting. Both discarded the extra hit. The strict branch alone was silent on all fights. No threshold was chosen using 006. The current experiment does not justify adding the branch to the dashboard.

## Reproduction

Run from Component 03 with the existing caches. 32 focused tests passed. No new manual labels, locked-test fitting, default checkpoint changes or dashboard changes.

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m src.backward_regions
& $py -B -m src.backward_trial
& $py -B -m src.backward_guard
& $py -B -m src.backward_calibration
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_backward_regions.py','tests/test_participant_map.py','tests/test_motion_tiles.py','tests/test_motion_recurrence.py','tests/test_bout_fusion.py']))"
```

[Region estimates](outputs/backward_regions_v1/provisional.json) · [Masked comparison](outputs/backward_regions_v1/masked_check.json) · [Coverage](outputs/backward_regions_v1/models/coverage.csv) · [First alarms](outputs/backward_regions_v1/models/confirmation/results.json) · [Calibration](outputs/backward_regions_v1/models/confirmation/calibration/results.json)
