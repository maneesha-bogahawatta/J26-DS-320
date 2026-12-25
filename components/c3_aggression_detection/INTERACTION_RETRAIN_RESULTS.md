# Interaction retraining on recovered pose caches

12 December 2026. CPU experiment. This candidate was trained on new pose caches produced with YOLO11n-Pose confidence 0.10, image size 960, ByteTrack and 15 fps sampling. The original ST-GCN and original interaction checkpoints and their thresholds were retained. No locked test source was fitted or used for threshold selection.

## Data and method

The original source-separated UBI-Fights training partition supplied 115 fitting contexts and 31 development contexts. Existing publisher onset times produced **weak/proxy** 1–3-second targets; these are not human-verified aggressive cues or first physical contact. The fitting and development source groups do not overlap. Re-extraction used the same global detector settings for all clips. Every new pose cache is hash checked against its source. The interaction model uses causal, observed two-person geometry and motion; missing pairs abstain. The three regularization candidates (0.1, 1, 10) were trained using the existing 49-feature readout and development threshold selection. The selected new checkpoint uses penalty 10 and score threshold 0.52. There were 348 positive and 1,542 negative usable fitting decisions. All three candidates hit 1/18 development proxy onsets and produced two false alarms on seven short development controls; penalty 10 had zero off-window fight warnings, which selected it. The frozen ST-GCN development comparison hit 1/18. Development controls span only 56 seconds and are not suitable for estimating an operational alarm rate.

## Previously used full-recording diagnostics

These 12 complete recordings are reused research diagnostics, not a new independent test. Four Re-DID fights have enough history for the main comparison. One additional fight has only 2.862 seconds before contact and is shown separately. Seven no-fight controls total 1,872 seconds (0.52 hour). All models used the same recovered pose caches in the primary comparison.

| Model on recovered poses | 1–3s hits, main fights | Short-history hit | Benign alarms / 0.52h | Alarms/hour | Usable benign decisions |
|---|---:|---:|---:|---:|---:|
| Retrained interaction, threshold 0.52 | 0/4 | 0/1 | 0 | 0.00 | 825/4,680 (17.63%) |
| Original interaction, threshold 0.65 | 0/4 | 0/1 | 1 | 1.92 | 825/4,680 (17.63%) |
| Current ST-GCN, threshold 0.60384 | 0/4 | 0/1 | 12 | 23.08 | 1,380/4,680 (29.49%) |

The interaction readout reduced observed false alarms from one to zero on these controls, but neither interaction model warned 1–3 seconds before contact in any of the five fight recordings. Its lower alarm count must be interpreted with 82.37% abstention on benign decisions. The 768-second control had zero usable person-pair decisions. The main fight recordings likewise have poor two-person coverage near contact; see [tracking recovery results](TRACKING_RECOVERY_RESULTS.md). This does **not** demonstrate successful early violence prediction or justify changing the default model.

The current ST-GCN is the unchanged checkpoint replayed on the new poses. Its older pose-cache version also missed all five contacts, with 34 benign alarms across these controls. Changes in pose coverage contributed to the alarm difference. Contact timestamps are external published diagnostic labels for Re-DID, not independently confirmed pre-contact cue annotations. No prospective or locked-test claim follows from these diagnostics.

## Provenance and repeatability

`src/prepare_interaction_retrain.py` rebuilds only fitting/development caches and validates original train groups. Its merge step assembles source-specific results with cache hashes and role checks. `src/interaction_cpu.py` accepts explicit manifest, pose-index and diagnostic-cache paths. The selected model and plans are in `outputs/interaction_retrained_v1/fit`; all 146 prepared contexts and pose receipts are in `outputs/interaction_retrained_v1/inputs`. Results are in `development.json`, `comparison.json` and per-cohort score CSVs. The old checkpoints, cache files, dashboards and teammates' components were not changed.

Run from PowerShell, using a **new output path** for a repeat run:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$python = (Resolve-Path '..\..\outputs\c3_cpu_runtime\python311\python.exe').Path
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$inputs = "outputs/interaction_retrain_$tag/inputs"
$fit = "outputs/interaction_retrain_$tag/fit"
& $python -B -m src.prepare_interaction_retrain --role fit --out $inputs
& $python -B -m src.prepare_interaction_retrain --role dev --out $inputs
& $python -B -m src.prepare_interaction_retrain --role merge --out $inputs
& $python -B -m src.interaction_cpu --manifest "$inputs/benchmark.json" --pose-index "$inputs/pose_index.json" --tracking-root outputs/tracking_recovery_v1 --out $fit
Get-Content "$fit/comparison.json"
```

The complete cache extraction is CPU intensive. A repeat on a new path will recompute it. Tests for causal interaction features, tracking recovery, first-contact evaluation and frozen comparisons passed (11 tests). `git diff --check` passed. The most important blocker remains absent usable pair poses at contact approaches; an additional head trained on those missing observations cannot recover visual evidence.
