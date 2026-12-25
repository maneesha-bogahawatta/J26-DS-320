# Frozen CPU control validation — 9 December 2026

Expanded evaluation using six additional source groups and **360 seconds** of
weak publisher no-fight validation footage. Four existing policies were hashed
and frozen before collection. No model fitting, threshold search or candidate
selection is part of this experiment. The default checkpoint is unchanged.

## Results

| Frozen model | Alarms on new 360 s | Observed alarms/hour | Usable scores |
|---|---:|---:|---:|
| Default ST-GCN | 10 | 100.00 | 439/900 (48.78%) |
| History-mask RGB candidate | 1 | 10.00 | 882/900 (98.00%) |
| UBI training-loss candidate | 1 | 10.00 | 882/900 (98.00%) |
| UBI + BEHAVE candidate | 1 | 10.00 | 882/900 (98.00%) |

All three RGB heads emitted their single warning on `n_337_0_0_1_0` at source time **15.2 s**. The default ST-GCN emitted ten warnings across four sources. These are alarms on weak publisher no-fight controls, not independently adjudicated false positives.

The earlier zero-control-alarm result does not generalize to all new sources. The new six-minute observed rate is 10 alarms/hour for every RGB head; this small, source-clustered sample does not establish a population rate or deployment reliability.

Pooling the earlier 672 seconds and these 360 seconds gives 1,032 seconds (17 min 12 s) of descriptive diagnostic exposure. The pooled data include previously examined cohorts and must not be presented as an untouched external test.

| Model | Pooled no-fight alarms / 1,032 s | Pooled observed alarms/hour | Prior repeated Re-DID timely hits |
|---|---:|---:|---:|
| Default ST-GCN | 25 | 87.21 | 0/26 |
| History-mask RGB candidate | 1 | 3.49 | 3/26 |
| UBI training-loss candidate | 1 | 3.49 | 3/26 |
| UBI + BEHAVE candidate | 4 | 13.95 | 4/26 |

**Conclusion:** the BEHAVE candidate retains its previously observed recall/false-alarm trade-off. This new cohort provides no evidence of a further recall improvement and no false-alarm advantage over the other RGB heads. No model is promoted and no threshold is retuned. The research goal remains unachieved.

Encoding completed locally in **448.30 seconds** for 882 RGB windows. This is offline processing and does not establish real-time performance.


## What this evaluation establishes

Each source supplies one 60-second center window, selected in deterministic
hash order. Groups already present in the original fit/development/external
bundle, previous longer controls, canonical validation cache indices and the
older v4 control CSV were excluded. The frozen roster records exclusion-file
hashes and all four checkpoint hashes before pose extraction starts.

Sources: `n_371_0_0_1_0`, `n_598_1_0_1_0`, `n_769_0_0_1_0`,
`n_337_0_0_1_0`, `n_339_0_0_1_0`, `n_76_0_0_1_0`.
Freshness means absence from these enumerated source-group histories; it is
not a claim that no other researcher or historical file ever examined them.

The existing YOLO11-Pose/ByteTrack extractor runs at 15 sampled frames/second.
There are 5,400 sampled pose frames, 900 model decision opportunities and 882
causal RGB windows. The pinned V-JEPA 2.1 encoder uses CPU, 128-pixel crop and
batch size 4. Encoder weights, transforms, eight-frame past/current sampling
and feature definitions match the frozen heads; no future-frame filling is used.

Replay uses each checkpoint's existing threshold and the unchanged causal
smoothing, confirmation, cooldown, missing-score and identity-reset policy.
Invalid scores stay unavailable; recording exposure is not reduced to exclude
pose abstention or RGB warm-up periods. Per-source scores and emitted warning
times are saved for all four models. Score coverage is reported alongside
alarms because a model that often abstains can appear quiet.

Labels remain **weak publisher no-fight labels**, not independently verified
scene annotations. These are bounded center windows, not representative
continuous CCTV population exposure. Six new minutes cannot establish a low
operational false-alarm rate. No 1–3-second recall is estimated on this
negative-only cohort. No new model should be promoted from this comparison.

## Why a fresh early-recall cohort was not added

The eligibility audit found 12 remaining UBI validation fight sources outside
the enumerated histories. **Zero** satisfy the existing 6.5-second pre-onset
context requirement. Most begin at an already labeled fight, and the remaining
short prehistories cannot supply a like-for-like existing-protocol comparison.
They were not relabeled, padded with fabricated prehistory or imported from the
locked test set. Partial-history experiments would require a separately stated
endpoint and would not replace full-protocol recall.

The audit is saved in
`outputs/fresh_frozen_controls_v1/positive_eligibility_audit.json`. Publisher
fight-onset proxies still do not independently establish threatening cues or
first physical contact. Prior Re-DID recall remains a repeated diagnostic;
this new negative cohort adds no independent positive-event evidence.

## Engineering and verification

- Reused the existing control sampler, pose cache, RGB exporter, encoder,
  feature builder and event replay. Added exclusion inputs and precollection
  checkpoint freezing to the sampler.
- Added `src/frozen_cpu_comparison.py`: exact frozen-checkpoint hash validation,
  source/split/label guards, encoder-provenance validation, fixed-threshold
  replay and per-model score-coverage reporting. There is no fitting code.
- **332 tests and 65 subtests passed**, one existing Starlette/httpx warning.
  New tests reject changed frozen checkpoints, incomplete policy sets, protected
  training/test sources, fight intervals and uncertain labels in negative
  exposure. Existing source-group sampler tests also pass.
- Upstream encoder deprecation/optional Hub warnings may be printed; local
  pinned-weight encoding does not require a Hub download.
- Existing models, datasets, pose caches, annotations and teammate components
  are retained. Dashboard code is unchanged. No commit or push was made.

## Artifacts and exact commands

Artifacts are under `outputs/fresh_frozen_controls_v1/`: `inputs/control_roster.json`,
`inputs/benchmark.json`, `inputs/pose/`, `inputs/rgb/`, `embeddings/`,
`pose_coverage.csv`, `positive_eligibility_audit.json` and `replay/`.

Repeat **evaluation of the completed cohort**, with no fitting:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.frozen_cpu_comparison --manifest outputs/fresh_frozen_controls_v1/inputs/benchmark.json --features outputs/fresh_frozen_controls_v1/embeddings --plan outputs/fresh_frozen_controls_v1/inputs/control_roster.json --candidate outputs/cpu_early_fusion_v1/candidate.pt --candidate outputs/cpu_training_loss_final_v1/candidate.pt --candidate outputs/three_dataset_transfer_fit_v1/candidate.pt --out "outputs/fresh_frozen_controls_v1/replay_$runTag"
```

Exact preparation/encoding commands used (these output directories already
exist; choose fresh names when regenerating):

```powershell
& ..\..\.venv\Scripts\python.exe -B -m src.prepare_temporal_controls --previous outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --exclude-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --exclude-index data/pose_cache/advanced_v1/val_index.json --exclude-index outputs/data_quality_v1/val_index.json --exclude-index outputs/early_onset_ubi_v1/fresh_validation/val_index.json --exclude-index outputs/fight_system_v1/extra_cohort/val_index.json --policy weights/baseline_weak_onset_guarded_v1.pt --policy outputs/cpu_early_fusion_v1/candidate.pt --policy outputs/cpu_training_loss_final_v1/candidate.pt --policy outputs/three_dataset_transfer_fit_v1/candidate.pt --sources 6 --seconds 60 --out outputs/fresh_frozen_controls_v1/inputs
$env:PYTHONPATH = (Join-Path (Get-Location) 'outputs/first_contact_full_v1/vjepa_deps')
& ..\..\.venv\Scripts\python.exe -B src/vjepa21_extract.py --repo outputs/first_contact_full_v1/meta_vjepa2 --weights outputs/first_contact_full_v1/vjepa21_encoder_range.safetensors --inputs outputs/fresh_frozen_controls_v1/inputs --out outputs/fresh_frozen_controls_v1/embeddings --device cpu --crop-size 128 --batch-size 4
```

Tests from the repository root:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320'
$c3Project = Join-Path (Get-Location) 'components/c3_aggression_detection'
$env:PYTHONPATH = @((Join-Path $c3Project 'data/phase1_work/testdeps'), (Join-Path $c3Project 'data/dashboard_deps_v1'), $c3Project, (Join-Path $c3Project 'legacy'), (Join-Path (Get-Location) 'dashboard/backend')) -join ';'
& .\.venv\Scripts\python.exe -B -m pytest components/c3_aggression_detection/tests components/c3_aggression_detection/tests_optional dashboard/backend/test_c3_integration.py -q -p no:cacheprovider
```
