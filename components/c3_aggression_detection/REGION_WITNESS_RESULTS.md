# Does the warning depend on the people in the selected region?

**Keep Motion Guard unchanged.** The paired crop check preserved the additional timely warning while reducing mean control alarms from 8.22 to 3.14 per hour. It still exceeds the 2.29 target and the existing player's 1.79. This is exploratory analysis of previously examined recordings.

## Evidence at the extra first warning

Recording 006 triggered at frame 124, 2.103 seconds before the published boundary. YOLO11s-Pose detected no people in either local crop. There were no published participant boxes for the three contributing observations. The crop covered both *provisional* regions inferred by backward tracking. Those estimates came from later observations and were used only after prediction. The source was held out of this fold's fitting and calibration.

Removing the corresponding motion cells plus a one-cell border reduced the spatial model score from −0.0112 to −0.1485 against a cutoff of −0.0709. None of 25 non-overlapping horizontal shifts of the same masks caused as large a drop. Some shifted masks also crossed the cutoff. This is a score intervention on one example. It cannot identify the people, establish intent or prove that the end-to-end system relied on them. The masks and control shifts are spatially correlated.

## A causal alternative for inference

For 54 fold-specific proposals after the existing order and recurrence checks, encode the winning 240 × 240 region and a patch at the same height on the opposite side of the frame. The latter may overlap up to 40 pixels horizontally. Require three of four CLIP confrontation-versus-ordinary comparisons to be positive and stronger locally than in the other patch. This filter uses only the current image. It preserves the upstream cooldown. The combined policy retains Motion Guard warnings. For the temporal comparison only, also score the same region on the preceding decision frame.

| Policy | Timely / 26 | Premature / 26 | Mean control alarms/h |
|---|---:|---:|---:|
| Motion Guard | 5 | 3 | 1.79 |
| With backward-trained branch | 6 | 7 | 8.22 |
| Require local prompt agreement | 6 | 6 | 3.74 |
| Also exceed opposite patch | 6 | 5 | 3.14 |
| Also exceed opposite and previous patches | 5 | 4 | 2.69 |
| Prompt agreement and nearby tracked pair | 5 | 4 | 2.99 |

Five source-held development folds. Each of 26 Re-DID fights counts once, using its first alert and video timestamps. Control rates average five runs on the same 68 weak controls (4,817.05 unique seconds). The paired crop policy produced 3, 6, 7, 3 and 2 control alarms respectively. Worst fold 5.23/h. With only the preassigned model per control the rate was 0.75/h, equal to Motion Guard. This single assignment misses the extra false alarms on other folds. The decoder logged an H.264 error. All requested frames returned, but decoding artifacts remain possible.

Median CPU time for the three CLIP patches was 105 ms across 54 proposals, excluding decoding and upstream work. This is not a delivery measurement. No new labels, weight updates, locked test access or dashboard changes. No independent validation of this filter.

## Reproduce from Component 03

26 focused tests passed.

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m src.region_witness
& $py -B -m src.region_attribution
& $py -B -m src.region_specificity
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_region_witness.py','tests/test_backward_regions.py','tests/test_interaction_prompt_gate.py','tests/test_participant_map.py','tests/test_motion_recurrence.py']))"
```

[Evidence](outputs/backward_regions_v1/models/confirmation/witness/evidence.json) · [Mask intervention](outputs/backward_regions_v1/models/confirmation/witness/audit/report.json) · [Paired crop results](outputs/backward_regions_v1/models/confirmation/witness/specificity/results.json)
