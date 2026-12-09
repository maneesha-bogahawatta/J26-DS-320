# Causal recurrent AI approach — 9 December 2026

Implemented and trained an actual nonlinear sequence model, rather than another
linear-score/ranking adjustment:

**Video → frozen V-JEPA features → causal GRU → predicted future visual features
+ early-risk score.**

The recurrent pilot **did not improve early-warning performance**. Both GRU
variants failed the existing development alert constraints and were disabled
for alerting by threshold selection. Their zero control alarms are therefore
not a success. Existing checkpoints and the dashboard default remain unchanged.

## Research basis and limits

Anticipative Video Transformer jointly learns action anticipation and future
feature prediction from past observations. This implementation borrows that
learning principle, using a much smaller CPU GRU; it is not an AVT reproduction
or an official pretrained violence-anticipation model.
[AVT, ICCV 2021](https://arxiv.org/abs/2106.02036)

A September 2026 preprint studies pre-incident risk using facial appearance,
audio and pose-derived motion on curated XD-Violence clips. Its task is
pre-onset clip classification with graded risk annotations, which differs
from continuous 1–3-second warnings and alarms/hour. Its published accuracy
must not be attributed to this project. A public downloadable release of its
curated clip mapping/graded labels was not established in the inspected article.
[Can We Anticipate Violence?](https://arxiv.org/html/2609.40014v1)

The relevant direction is **human-interaction-centered, causal risk forecasting**,
with honest event-level validation. Generic whole-scene future prediction alone
does not establish anticipation of threatening behavior. This pilot remains
whole-scene RGB: no face-crop, pair-crop, audio, multi-camera identity or verified
threatening-cue module was added or claimed.

## Why dense inputs were necessary

The preceding fitting cache stores only a small sampled subset of decision
windows. Treating those sparse samples as a dense sequence could let a model
learn class-dependent cache availability instead of temporal motion.

`prepare_dense_sequence_inputs.py` therefore selects **16 fight and 16 no-fight
source groups** in stable hash order from existing fitting roles only. Fight
contexts require at least 6.5 seconds of pre-onset context. Original locked
training roles, source hashes, cache hashes and per-record targets are checked.
Existing pose caches provide frame mapping and scene boundaries; no new YOLO
extraction, manual annotations or AI-generated truth labels are used.

All original decision positions are exported as causal eight-frame RGB clips.
There are **823 encoded decision windows**. The encoder reuses **239** existing
embeddings only after validating encoder provenance, original image/feature
receipts, matching decision cutoffs and identical eight-image JPEG hashes.
It computes **584** missing embeddings. CPU encoding took **357.03 seconds**.
Original sparse caches are not replaced.

Supervised fitting has **79 weak positives and 536 weak negatives**, plus
208 unlabeled windows excluded from classification loss. The self-supervised
forecast objective has **759** actual future-feature targets. Those targets
are training observations, not annotated precursor decisions. Independent
sources number 32, not 823.

## Model and training

- Observation history: at most 11 real feature vectors over the previous
  four seconds; the underlying individual RGB snippets also have their own
  trailing observation interval. No absolute video position or onset is an input.
- Reset on scene changes or observation gaps over one second. Missing features
  are not interpolated or copied. No history crosses videos.
- Right-padded sequences use packed GRU processing; padded positions cannot
  influence the hidden state. Random fitting-history truncation independently
  discards older observations, limiting reliance on history length.
- A 32-unit GRU predicts the visual feature at **+0.8 seconds** and supplies an
  early-risk head. The separate risk target remains the existing weak
  publisher-onset **1–3-second** proxy; the two horizons are not interchangeable.
- Future observations are used only as supervised forecast targets in fitting.
  Inference does not even construct those future targets.
- Compare classification-only GRU against GRU plus future-MSE weight 0.1.
  Both have the same architecture and use seeds **7, 19, 43**, fixed 60 epochs,
  AdamW learning rate 0.003, weight decay 0.01 and gradient clipping 1.0.
- Seed probabilities are averaged. No best seed/epoch is chosen externally.
- A matched linear baseline uses the same fitting sources and input representation.
  Existing full-data linear heads are separate historical comparators.

The initial representation used 32 fitting-only PCA components, retaining
89.38% of fitting feature variance. All matched models failed development
selection. Retained variance does not demonstrate preservation of aggression
signals. A development-motivated follow-up retained all 768 normalized features
and learned the projection through the network. The PCA pilot has 8,545
parameters per recurrent model; the learned-projection model has **57,121**.
Neither changes the frozen V-JEPA backbone.

## Results and deployment decision

Development selection uses the unchanged source-separated UBI development
cohort, existing fixed threshold grid and current ST-GCN alarm/off-window
budgets. Event evaluation has 18 eligible weak onsets and seven short no-fight
contexts. Neural thresholds were not relaxed using Re-DID.

| Representation / model | Development timed hits / 18 | Threshold | Result |
|---|---:|---:|---|
| PCA matched linear | 0 | 1.000001 | Alerting disabled |
| PCA GRU classification | 0 | 1.000001 | Alerting disabled |
| PCA GRU + future objective | 0 | 1.000001 | Alerting disabled |
| Full-feature matched linear | 1 | 0.85 | Eligible, selected within this pilot |
| Learned-projection GRU classification | 0 | 1.000001 | Alerting disabled |
| Learned-projection GRU + future objective | 0 | 1.000001 | Alerting disabled |

The threshold above one is the existing explicit disabled fallback, not a
calibrated risk threshold. The models still compute neural scores; they do not
qualify to emit research warnings under the selected policy.

On repeated Re-DID diagnostics all new pilot models emit **0/26** timely
warnings. The full-feature matched linear model emits four alarms on the older
480-second controls and none on the short/later controls. Both GRU variants
emit no warnings because they are disabled. No zero-alarm advantage is claimed.
The prior pairwise trial's 5/26 diagnostic result is retained as historical
evidence, not replaced with these inferior pilot checkpoints.

## What the diagnostic gap shows

Full-feature, three-seed ensemble window discrimination on existing weak labels:

| Model | Fitting AUROC | Development AUROC | Development average precision |
|---|---:|---:|---:|
| Matched linear | 0.9865 | 0.4617 | 0.1662 |
| GRU classification | 1.0000 | 0.4774 | 0.1603 |
| GRU + future objective | 1.0000 | 0.4236 | 0.1495 |

Fitting has 615 labeled windows, including 79 positives. Development window
discrimination has 519 eligible weak-label windows, including 90 positives.
These overlapping windows are not independent observations and their AUROC
is not verified event recall.

The large fitting/development gap is evidence of poor generalization/overfitting
in this small pilot. It is not proof that every temporal architecture is unsuitable.
The future objective reduces fitting future-feature MSE from a zero-predictor
baseline of 0.9918 to **0.9288**, but this does not improve early-risk validation.
Learning some visual predictability is not equivalent to learning impending
physical violence. Which part is caused by source diversity, scene appearance,
target ambiguity or model capacity requires further controlled evidence.

## Verification and preserved project state

- **338 tests and 65 subtests passed**, one existing Starlette/httpx warning.
- New checks cover causal-prefix invariance, gap/scene resets, padding immunity,
  training-only source selection, exact-image reuse and forbidding future-target
  construction during inference.
- Saved-checkpoint CLI inference reproduces the learned future model's recorded
  Re-DID replay. All trained parameters are finite.
- Existing checkpoint hashes, including all four policies from the preceding
  frozen-control plan, are unchanged. The default ST-GCN SHA256 remains
  `954559460c10b85c25b532b5f7aa7d28edb141f38b308ebaeb199aca6c4d7820`.
- No locked test video is fitted, tuned or evaluated. No original dataset,
  annotation, cache or checkpoint is deleted/replaced. Dashboard and teammate
  components are unchanged. No commit or push.

## Code and artifacts

- `src/prepare_dense_sequence_inputs.py`: fitting-only dense RGB export using
  existing pose metadata and exporter.
- `src/vjepa21_extract.py`: optional authenticated per-window cache reuse;
  ordinary extraction/reuse remains available.
- `src/causal_latent_gru.py`: real-history builder, recurrent network and
  training-only future target construction.
- `src/train_causal_gru.py`: matched training, three-seed ensembles, fixed
  development selection and repeated diagnostic evaluation.
- `src/replay_causal_gru.py`: checkpoint-only inference with no fitting.
- `outputs/causal_gru_v1/inputs/` and `embeddings/`: immutable dense inputs,
  source plan and feature receipts.
- `outputs/causal_gru_v1/fit/`: PCA pilot and all checkpoints/results.
- `outputs/causal_gru_v1/learned_fit/`: full-feature pilot, `plan.json`,
  `development.json`, `diagnostics.json`, `fit_quality.json`, all checkpoints
  and score timelines.
- `outputs/causal_gru_v1/checkpoint_replay/`: saved-model inference smoke check.

## Exact PowerShell commands

Re-run the learned-projection experiment using completed dense features:

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.train_causal_gru --inputs outputs/causal_gru_v1/inputs --features outputs/causal_gru_v1/embeddings --control-manifest outputs/temporal_frozen_v1/long_controls_inputs/benchmark.json --control-features outputs/temporal_frozen_v1/long_controls_embeddings --extra-control-manifest outputs/fresh_frozen_controls_v1/inputs/benchmark.json --extra-control-features outputs/fresh_frozen_controls_v1/embeddings --out "outputs/causal_gru_v1/learned_fit_$runTag" --epochs 60 --representation learned
```

Run saved-model inference without training:

```powershell
$runTag = Get-Date -Format yyyyMMdd_HHmmss
& ..\..\.venv\Scripts\python.exe -B -m src.replay_causal_gru --model outputs/causal_gru_v1/learned_fit/causal_gru_future.pt --manifest outputs/first_contact_full_v1/colab_bundle/gpu_inputs/benchmark.json --features outputs/first_contact_full_v1/cpu128_embeddings --out "outputs/causal_gru_v1/replay_$runTag"
```

Preparation/encoding commands used, requiring fresh output paths for regeneration:

```powershell
& ..\..\.venv\Scripts\python.exe -B -m src.prepare_dense_sequence_inputs --out outputs/causal_gru_v1/inputs
$env:PYTHONPATH = (Join-Path (Get-Location) 'outputs/first_contact_full_v1/vjepa_deps')
& ..\..\.venv\Scripts\python.exe -B src/vjepa21_extract.py --repo outputs/first_contact_full_v1/meta_vjepa2 --weights outputs/first_contact_full_v1/vjepa21_encoder_range.safetensors --inputs outputs/causal_gru_v1/inputs --out outputs/causal_gru_v1/embeddings --device cpu --crop-size 128 --batch-size 4 --reuse outputs/first_contact_full_v1/cpu128_embeddings --reuse-inputs outputs/first_contact_full_v1/colab_bundle/gpu_inputs
```

## Remaining research requirement

The engineering now supports actual causal recurrent/future-feature learning
on local CPU. It does not establish a successful early-violence system. The
next justified research direction is a source-diverse, human-interaction-centered
pre-incident task, using existing published cue/contact annotations where
available, with continuous-video lead-time and false-alarm evaluation kept
separate from clip classification. Publicly released pre-incident labels would
avoid new manual annotation; their availability must be verified before
promising such a training set. AI-generated cues can only be provisional.

Do not keep training variants against repeatedly viewed Re-DID clips until a
large number appears. Do not deploy the disabled GRU checkpoints or claim
that adding a larger AI model alone solved the target-definition/data problem.
