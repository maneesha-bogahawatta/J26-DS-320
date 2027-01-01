# Interaction-focused pose model CPU experiment

11 December 2026.

Implemented and tested an interaction-focused model using existing pose caches. The model achieved 1/18 timely warnings on development and 0/4 on the primary full-recording diagnostic, with 0/1 on the short-history diagnostic. The selected default ST-GCN achieved 2/18 on development and the same zero diagnostic hits. The new model emitted zero control alarms, but supplied a usable score at only 782/4,680 benign decision points (16.71%). These results do not support promotion.

## Implementation

[src/interaction_cpu.py](src/interaction_cpu.py) selects the closest pair of currently tracked people with observed shoulders. Distance is normalized by average bounding-box height. The 12 frame features measure shoulder separation, horizontal/vertical separation, nearest observed wrist to the other torso, raised wrists, box overlap, visibility, wrist availability, closing speed and observed wrist motion with availability masks.

Current, mean, maximum and endpoint-trend features from up to four seconds of history, plus normalized history duration, form 49 inputs to a trained regularized logistic model. Pair identity changes, scene changes, observation gaps over one second and missing pairs reset history. Missing and estimated joints supply no wrist-motion measurements. Pair selection never uses the future fighter identity or contact annotation.

This implements the pose-interaction branch of the proposed approach. Pair-cropped RGB and audiovisual fusion remain future experiments. The closest-pair assumption can miss a more distant relevant interaction. Pixel-derived distances can vary with camera perspective and motion.

Training reuses the original 115 fitting and 31 development contexts and their existing source groups. Labels remain the existing weak UBI publisher-onset targets, with 170 positive and 716 negative usable training decisions. These overlapping windows do not represent 886 independent encounters. Data availability masks and abstentions are explicit. The source/class-weighting and threshold policy reuse existing project functions.

Three regularization settings were tested on development. Selection favors timely hits, then fewer benign alarms, then fewer off-window warnings.

| L2 penalty | Selected threshold | Development hits / 18 | Benign alarms | Off-window warnings |
|---|---:|---:|---:|---:|
| 0.1 | 0.77 | 1 | 0 | 1 |
| **1.0** | **0.65** | **1** | **0** | **0** |
| 10.0 | 0.52 | 1 | 0 | 2 |
| Current ST-GCN | 0.603839 | 2 | 2 | 4 |

The selected checkpoint was saved and reloaded before diagnostic evaluation. Its state was checked for exact equality. The split manifest, baseline, feature implementation and pose cache hashes are recorded in plan.json. UBI test sources were excluded. The baseline replay exactly reproduced the earlier result objects.

## Full-recording comparison

The four primary fight sources were previously evaluated as excerpts. The fifth source has contact at 2.862 seconds and only a short observable warning interval. All five have now been used in prior diagnostics. These measurements are repeated diagnostics.

| Frozen model | Primary recall | Short-history recall | Alarms / 1,872 benign seconds | Observed FA/h | Benign score coverage |
|---|---:|---:|---:|---:|---:|
| Interaction pose model | 0/4 | 0/1 | 0 | 0.00 | 782/4,680 |
| Current ST-GCN | 0/4 | 0/1 | 34 | 65.38 | 1,648/4,680 |
| Prior development-selected RGB | 0/4 | 0/1 | 0 | 0.00 | 4,659/4,680 |

Both the primary and short-history recall denominators include abstentions. Control exposure is all 31 min 12 s across seven recordings. Zero emitted alarms includes periods where the model could not produce a score. The continuous 12 min 48 s control had zero usable pair scores for the new model. Processing used cached video timestamps and does not establish real-time end-to-end latency.

## Why the pair model missed the events

We inspected every cached pose frame in the observable 1–3-second pre-contact interval.

| Source | Cached frames in interval | Frames with at least two tracked people |
|---|---:|---:|
| pos_008_small | 31 | 0 |
| pos_022_small | 31 | 0 |
| pos_025_small | 30 | 0 |
| pos_030_small | 31 | 30 |
| pos_011_small | 28 | 0 |

Only pos_030_small supplied usable pair features at the target decision points. Its maximum interaction score was 0.52195, below the development-selected threshold of 0.65. The absence of two tracked people in the other caches prevents this implementation from evaluating their pair interaction. This cache audit does not establish whether the original video contains visible people or whether another detector could recover them.

Existing cache extraction therefore limits this specific implementation independently of the chosen classifier. Further improvement requires measuring whether detection/tracking can recover two-person evidence, plus better source generalization. Another training run on identical pair availability cannot recover observations absent from the cache.

## Verification and runtime

Nine tests passed across test_interaction_cpu.py, test_first_contact.py and test_frozen_cpu_comparison.py. They cover future-frame independence, track/scene resets, missing wrists, missing pairs, long gaps, person-order invariance and existing contact/frozen-policy evaluation. Independent CSV recounts matched reported coverage, decision totals and warning times.

The existing virtual environment failed because its base Python executable was absent. An official Python 3.11.9 embedded runtime was downloaded to the workspace and configured to use the existing virtual environment packages. The experiment ran with CPU PyTorch. The runtime lives under the project-level outputs/c3_cpu_runtime/python311 directory.

The first run stopped at a baseline-equality check because the runner omitted the published contact-frame field when reconstructing label metadata. The field was restored. The final completed run is outputs/interaction_cpu_final_v1. Earlier attempt directories are retained for provenance.

## Reproduce

From PowerShell, use the workspace runtime. Choose a new output directory for each run.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$python = (Resolve-Path '..\..\outputs\c3_cpu_runtime\python311\python.exe').Path
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -m src.interaction_cpu --out "outputs/interaction_cpu_$tag"
& $python -B -c "import sys; sys.path.insert(0,'data/phase1_work/testdeps'); import pytest; raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','tests/test_interaction_cpu.py','tests/test_first_contact.py','tests/test_frozen_cpu_comparison.py']))"
```

The completed [comparison](outputs/interaction_cpu_final_v1/comparison.json), [development results](outputs/interaction_cpu_final_v1/development.json), [frozen plan](outputs/interaction_cpu_final_v1/plan.json), saved candidate.pt and per-cohort score CSVs provide the experiment record. The default checkpoint was retained because this candidate did not improve timely recall.
