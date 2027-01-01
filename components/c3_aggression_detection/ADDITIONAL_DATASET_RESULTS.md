# Additional-dataset CPU research results — 9 December 2026

Two additional datasets were used in actual CPU training experiments:
Edinburgh BEHAVE activity-onset proxies and existing RWF-2000 training
NonFight clips. The selected UBI+BEHAVE model raises timely Re-DID recall
from the preceding candidate's **3/26 to 4/26 (15.38%)**, but raises observed
no-fight control alarms from **zero to three**. Adding RWF negatives then
reduces development sensitivity, so those variants are rejected. A reliable
1–3-second warning system has **not** been achieved. The default checkpoint
remains unchanged.

## Implemented AI workflow

Publisher labels and authenticated local videos → source-grouped causal RGB
windows → frozen V-JEPA 2.1 ViT-B/16 CPU128 embeddings → masked recent/change
features → weighted linear anticipation head → smoothed/confirmed warning
policy → source-time event metrics and timestamped diagnostic timelines.

The implementation reuses `contact_gpu_inputs.archive_context`, the existing
encoder, `cpu_early_fusion.features_for`, `vjepa_contact_probe.fitted_head`,
threshold selection and `compare_first_contact.replay`. Added modules prepare
dataset-specific inputs and orchestrate transfer experiments; they do not
duplicate pose extraction, model architectures or dashboard components.

## Dataset roles and label quality

| Dataset | Actual use | Evidence status |
|---|---|---|
| Existing UBI-Fights | Fit and source-separated internal development | Weak publisher fight-onset proxies; no new verified precursor labels |
| Edinburgh BEHAVE interactions | Auxiliary fitting only | Publisher acted activity intervals; physical-contact boundary unverified |
| Existing RWF-2000 train/NonFight | Auxiliary negative fitting only | Weak clip-level nonfight class; no contact or precursor timestamps inferred |
| Existing Re-DID cohort | Repeated external diagnostic after freezing selection | Existing publisher contact-time evaluation protocol; 26 eligible recordings |
| Existing short/long UBI validation controls | Diagnostic replay only | Existing weak no-fight contexts, 672 seconds total |

BEHAVE's publisher permits research use with citation and provides activity
start/end frames. Those are **not documented first-contact timestamps**. We
retain them as weak activity-onset proxies. Group-level benign activities
also remain weak scene-negative proxies because other people and incomplete
annotations may introduce uncertainty.
[Publisher documentation and citation](https://groups.inf.ed.ac.uk/vision/DATASETS/BEHAVEDATA/INTERACTIONS/index.html)

RWF-2000 provides short surveillance clips labeled violent/nonviolent. Only
the existing training NonFight directory is read for fitting. Its Fight clips
are not assigned artificial early-onset times.
[Official release description](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)

### BEHAVE ingestion audit

- Downloaded official `index.html`, `markup.txt` and four AVI subclips, totaling
  62,173,180 video bytes; SHA256 receipts preserve their identity.
- `59800-66750.avi` advertises 6,951 frames but decodes as 7,410 at 25 FPS.
  Excluded it; no offset or timestamp correction was guessed.
- Three malformed or invalid markup rows were excluded with line-number reasons.
- Merged overlapping/contiguous Fight intervals before defining event proxies.
  Exported six pre-onset contexts and eight benign contexts from valid videos.
- All subclips use **one recording-session source group**, fitting only. They
  are not counted as independent cameras/events across fit and development.
- Every image window uses eight past/current frames. No frame after the score
  cutoff is included. Existing scene-bounded temporal change features are reused.
- 196 embeddings add **30 weak positive and 166 weak negative windows**. Original
  UBI fitting has 242 positives / 328 negatives; combined counts are 272 / 494.
- CPU encoding took **90.61 seconds**. The raw source videos, publisher markup,
  sampling plan, causal image archives and embeddings are retained.

### RWF negative ingestion audit

- Froze 12 training NonFight clips from different filename-derived source groups
  in a stable SHA-based order, before training. Multiple segments of a source
  stay in one group. No RWF validation clip is used for fitting.
- Screened exact UBI content hashes and sparse duration-independent perceptual
  frame matches against existing UBI fingerprints, Re-DID media identities and
  previously selected negatives. Locked UBI test videos were not opened.
- This sparse screen is **not exhaustive temporal-crop/re-encoding matching**.
  Unknown cross-dataset overlap remains a publication limitation. It is not
  evidence that leakage is impossible.
- Exported 120 negative embedding windows; three-dataset fitting has **272
  weak positives / 614 weak negatives**. No positive RWF onset label was created.
- CPU encoding took **53.02 seconds**. New inputs reuse existing local videos.
- A JPEG-diversity audit found eight distinct encoded image payloads in every
  exported BEHAVE and RWF window. This checks exact duplicate frames, not motion
  quality or effective frame rate.

## Fitting and selection

Frozen encoder; 1,537-dimensional masked recent/change features; linear head.
Existing training-only hard-negative weighting strength 3, same-source ranking
weight 0.1 and L2 penalty 0.3 are retained. No inference policy is changed.

The first experiment compares UBI-only with BEHAVE shares of 10% and 25% of
each class's training weight. Source/class mass is preserved within each
domain. Its selected model is frozen before diagnostic replay.

| BEHAVE experiment | Weak fitting + / − | Threshold | Dev timed hits / 18 | Dev no-fight alarms | Dev off-window warnings |
|---|---:|---:|---:|---:|---:|
| UBI-only control | 242 / 328 | 0.76 | 3 | 0 | 3 |
| BEHAVE share 10% — selected | 272 / 494 | 0.81 | 3 | 0 | 2 |
| BEHAVE share 25% | 272 / 494 | 0.78 | 3 | 0 | 4 |

The second experiment retains the 10% BEHAVE mix and adds RWF with 10% or 25%
of negative-class weight; positive-class mass is unchanged. Source weighting
is followed by within-source hard-negative reweighting. Configurations are
saved in a plan before fitting, and selection uses UBI development only.

| RWF experiment | Weak fitting + / − | Threshold | Dev timed hits / 18 | Dev no-fight alarms | Dev off-window warnings |
|---|---:|---:|---:|---:|---:|
| UBI+BEHAVE control — retained | 272 / 494 | 0.81 | 3 | 0 | 2 |
| RWF negative share 10% — rejected | 272 / 614 | 0.81 | 1 | 0 | 1 |
| RWF negative share 25% — rejected | 272 / 614 | 0.79 | 1 | 0 | 1 |

Both trials prioritize development timed hits within the existing ST-GCN
false-alarm/off-window budgets, then fewer control alarms, then fewer
off-window warnings; exact ties keep the first control. No model or threshold
is selected using Re-DID or the diagnostic no-fight controls. Rejected RWF
models receive no external-performance claim.

## Repeated diagnostic comparison

| Endpoint | Default ST-GCN | Previous CPU loss candidate | Selected UBI+BEHAVE |
|---|---:|---:|---:|
| Contact events warned 1–3 s early | 0/26 | 3/26 | **4/26** |
| Timed warning recall | 0% | 11.54% | **15.38%** |
| Off-window warnings on fight recordings | 2 | 5 | 4 |
| Alarms on 24 short controls / 192 s | 7 | 0 | 0 |
| Alarms on 12 longer controls / 480 s | 8 | 0 | 3 |
| Observed alarms per combined control hour | 80.36 | 0 | 16.07 |

The earlier history-mask RGB candidate also had 3/26 hits, zero control alarms
and four off-window warnings. The new model therefore adds one timely hit
while worsening the observed control-alarm endpoint. It does not dominate
the previous experimental candidates.

Selected candidate hits: `pos_008_small` lead 1.30 s; `pos_020_small` lead
2.03 s; `pos_025_small` lead 2.48 s; `pos_029_small` lead 1.28 s. Median lead
is 1.67 s. All four pass the existing one-frame timing sensitivity check.
Three control alarms occur in `n_29_1_0_1_0` at 18.8, 26.4 and 36.0 seconds.
Unavailable model scores remain misses in the 26-event denominator.

These sources have been examined in earlier experiments. Results are repeated
diagnostics, not an untouched external test. The normal exposure is only
11 min 12 s, and one additional hit is too little evidence of reproducible
generalization. **The goal of higher recall together with fewer false alarms
than the previous experimental candidate remains unmet.** No verified
threatening-cue prediction or calibrated confidence percentage is claimed.

## Tests and preservation

- **330 tests and 65 subtests passed**, one existing Starlette/httpx warning.
- New tests cover malformed publisher intervals, merging fights, excluding
  incorrect media timelines, fitting-only weak-label export, source grouping,
  sparse overlap screening, domain/class weight preservation and rejecting
  positive labels in a negative-only transfer domain.
- The independently repeated selected-head fits in the BEHAVE and RWF ablations
  have **bit-identical head tensors, thresholds and diagnostic results**.
- `git diff --check` passed. Default checkpoint SHA256 remains
  `954559460c10b85c25b532b5f7aa7d28edb141f38b308ebaeb199aca6c4d7820`.
- Locked UBI test data supplies no fitting, threshold selection or metric rows.
  Existing datasets, annotations, caches and checkpoints are retained.
- Dashboard and teammate components were not edited. No commit or push.

Encoder execution emitted upstream deprecation warnings and an optional
`huggingface_hub` import warning about `tqdm`; local pinned-weight encoding
completed with finite, authenticated feature outputs. No Hub download was used
for encoding.

## Saved artifacts

- `outputs/behave_transfer_v1/release.json`, `sampling_plan.json`, `inputs/`,
  `embeddings/`, `frame_diversity_audit.json`.
- `outputs/rwf_negative_transfer_v1/inputs/roster.json`, `inputs/benchmark.json`,
  `embeddings/encoding.json`.
- `outputs/behave_transfer_fit_v1/`: original transfer selection and comparison.
- `outputs/three_dataset_transfer_fit_v1/`: final ablation, retained opt-in
  `candidate.pt`, `plan.json`, `development.json`, `comparison.json`,
  per-source decision timelines and `verification.json`.

## Exact PowerShell commands

Use fresh output names for a new execution; completed caches are immutable.
From the component directory, repeat fitting with the completed embeddings:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.behave_transfer_experiment --manifest outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --features outputs/first_contact_full_v1/cpu128_embeddings --auxiliary outputs/behave_transfer_v1 --auxiliary-features outputs/behave_transfer_v1/embeddings --negative-inputs outputs/rwf_negative_transfer_v1/inputs --negative-features outputs/rwf_negative_transfer_v1/embeddings --control-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --control-features outputs/temporal_frozen_v1/long_controls_embeddings --out "outputs/three_dataset_transfer_$runTag"
```

Rebuild the additional datasets/embeddings when necessary (downloads require
network access; the frozen Meta checkout and converted weights already exist):

```powershell
$runTag = Get-Date -Format yyyyMMdd_HHmmss
$behaveRun = "outputs/behave_transfer_$runTag"
$rwfRun = "outputs/rwf_negative_transfer_$runTag"
& ..\..\.venv\Scripts\python.exe -B -m src.prepare_behave_transfer --out $behaveRun
if ($LASTEXITCODE -ne 0) { throw 'BEHAVE preparation failed' }
& ..\..\.venv\Scripts\python.exe -B -m src.prepare_rwf_negatives --out "$rwfRun/inputs"
if ($LASTEXITCODE -ne 0) { throw 'RWF preparation failed' }
$env:PYTHONPATH = (Join-Path (Get-Location) 'outputs/first_contact_full_v1/vjepa_deps')
& ..\..\.venv\Scripts\python.exe -B src/vjepa21_extract.py --repo outputs/first_contact_full_v1/meta_vjepa2 --weights outputs/first_contact_full_v1/vjepa21_encoder_range.safetensors --inputs "$behaveRun/inputs" --out "$behaveRun/embeddings" --device cpu --crop-size 128 --batch-size 2
if ($LASTEXITCODE -ne 0) { throw 'BEHAVE encoding failed' }
& ..\..\.venv\Scripts\python.exe -B src/vjepa21_extract.py --repo outputs/first_contact_full_v1/meta_vjepa2 --weights outputs/first_contact_full_v1/vjepa21_encoder_range.safetensors --inputs "$rwfRun/inputs" --out "$rwfRun/embeddings" --device cpu --crop-size 128 --batch-size 2
if ($LASTEXITCODE -ne 0) { throw 'RWF encoding failed' }
```

Tests from the repository root:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320'
$c3Project = Join-Path (Get-Location) 'components/c3_aggression_detection'
$env:PYTHONPATH = @((Join-Path $c3Project 'data/phase1_work/testdeps'), (Join-Path $c3Project 'data/dashboard_deps_v1'), $c3Project, (Join-Path $c3Project 'legacy'), (Join-Path (Get-Location) 'dashboard/backend')) -join ';'
& .\.venv\Scripts\python.exe -B -m pytest components/c3_aggression_detection/tests components/c3_aggression_detection/tests_optional dashboard/backend/test_c3_integration.py -q -p no:cacheprovider
```

## What the next research stage must establish

More active-fight labels alone do not establish threatening-cue anticipation.
The added activity proxies remain uncertain about first contact, and the
negative-only transfer reduced development recall. The measured trade-off
requires source-diverse pre-contact fitting examples and a prospectively frozen
negative-calibration cohort, with fresh contact-time evaluation kept separate.
Existing publisher labels can support that stage without new manual labeling,
but weak labels must retain their status. Exhaustive cross-dataset overlap
screening and substantially longer normal-video exposure are also needed before
publication or deployment claims. No reliable performance gain can be promised
in advance of those measurements.
