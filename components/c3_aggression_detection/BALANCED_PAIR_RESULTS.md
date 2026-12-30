# Can balancing motion examples rescue early warnings?

**Decision — reject this candidate.** The CPU experiment used existing labels only. Neither pair model issued a timely first warning on Re-DID. No dashboard or deployed checkpoint changed.

## Evaluation

A hit requires the first warning on a recording to precede the published fight boundary by 1–3 seconds. The 26 Re-DID recordings are previously examined development examples. The 68 weak control recordings provide 4,817.05 unique seconds. Rates below average five passes over the same controls. Neither the new model nor V1 changes between passes. The experimental motion guard uses different fold models. All results use video timestamps and exclude delivery latency.

| Policy | Timely | Premature | Silent before contact | Mean control alarms/h |
|---|---:|---:|---:|---:|
| Archived V1 | 1/26 (3.85%) | 8 | 17 | 0.75 |
| Archived motion guard | 5/26 (19.23%) | 3 | 18 | 1.79 |
| Empirical density | 0/26 | 0 | 26 | 0.75 |
| Balanced density | 0/26 | 0 | 26 | 3.74 |

The motion guard ranges from 0 to 2.99 alarms/h across the five passes. Its assigned-fold rate is 0.75/h. It remains a development reference, with no independent reliability claim.

## Why the balanced model failed

Only seven fight prefixes had any pair with two consecutive scoreable observations in the target window. None of the five motion guard hits had such a pair there. Even where a pair exists, its members may be bystanders. The highest target-window score was 0.2789, below the frozen 0.3018 cutoff. Five distinct Avenue controls (01, 02, 03, 10, 11) crossed that cutoff. Any lower cutoff preserves at least one alarm per such recording, already 3.74/h. This rules out achieving the joint target by threshold adjustment alone on these cached streams.

Both variants stayed silent on 20 UT sequences held out by scene and six CAVIAR clips. On CAVIAR this held for original detections, rotated detections and retracked publisher boxes. These are activity-start proxies. No new verified contact labels were generated.

## Method and next decision

From UT-Interaction, take 20 geometric and temporal features per pair and compare them with Gaussian kernels. The empirical version counts each observation equally. The balanced version assigns equal total weight to physical, social, competing and quiet examples, then equal recording weight within each type. The bandwidth uses training standard deviations in both variants. The score is a relative density, not a calibrated probability.

Require two successive scores on the same track pair, take the smaller, then maximize over pairs. Use a five-second cooldown. Fit the cutoff from the higher 90th percentile of per-recording pre-window maxima, leaving each training recording out in turn. Held-scene UT results use a nested fit. Freeze the all-UT levels before transfer. The external comparison reuses the V1 event file and checks video digests, clocks, pose hashes and training disjointness. No locked test fitting or new manual labels.

A mandatory linked-pair check would discard every timely motion guard case in this cohort. Prioritize evidence that remains visible at a distance, with identity checks used only when available. Evaluate on independent footage before making a deployment claim.

## Reproduction

From components/c3_aggression_detection in PowerShell with the existing caches, 32 focused tests passed.

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m src.balanced_pair
& $py -B -m src.balanced_transfer
& $py -B -m src.balanced_fixed
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_fixed_pair_memory.py','tests/test_balanced_pair.py','tests/test_dyad.py','tests/test_caviar_pair_tracking.py','tests/test_caviar_tile_detection_screen.py']))"
```

See outputs/balanced_pair_v1/fit.json, transfer/results.json and fixed.json for thresholds, first-warning counts, peaks and control alerts.
