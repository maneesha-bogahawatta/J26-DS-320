# RCF-Net: isolated response-change forecasting experiment

This implements the proposed compact research model and experiment workflow. It
does **not** establish that the operator is a new scientific invention or that it
predicts aggression reliably. Existing C3 checkpoints, entry points, dashboard
contracts and operational notification policy are unchanged.

The full network has 86,551 trainable parameters. Frozen ASR and text encoders
are optional and excluded from that number. No new packages or models are loaded
by the supported C3 runtime. Speech imports and model downloads are explicit.

## What the experiment measures

- First visible harmful contact within 0–1, 1–2 or 2–3 seconds, versus no contact
  within three seconds; four-class softmax gives consistent cumulative horizons.
- Current physical aggression and current audible person-directed threats/insults.
- Two-person interactions; crowds cause abstention instead of arbitrary top-two
  selection. Audio is scene-level evidence, never attributed to an identified person.
- Causal recorded-video replay. End-to-end real-time performance is unvalidated.

The shared encoder uses 32/64-channel graph/left-padded temporal blocks and
per-token LayerNorm. Six regions are head, torso, left/right arms and left/right
legs. Shared directed relations compare earlier person A with current person B
at 0, .2, .6 and 1.0 second lags. Confidence-weighted relation means in the last
second are contrasted with those 2–4 seconds earlier. Masked edge attention and
mean/absolute-difference directional pooling make person-slot swapping invariant.
Diagnostic attention weights are not explanations of intent or causation.

Existing cached histories contain at most about 3.13 seconds. Preparing 91-frame
windows does not invent missing history: extraction bounds must supply it. The
new operator masks missing reference observations; `response_available` records
whether the comparison was supported. Compare with the 48-frame history.

## Start the real 20-clip annotation pilot

Run commands from this component directory with the repository Python:

```powershell
$RCFPython = (Resolve-Path '..\..\outputs\c3_cpu_runtime\python311\python.exe').Path
& $RCFPython -B -m src.response_forecast --help
& $RCFPython -B -m src.response_forecast prepare --pilot --out-dir outputs/rcf_review_pilot_v2
```

The implementation run already prepared `outputs/rcf_review_pilot_v1/review.html`,
its cohort manifest and two blank JSON templates. Open that local HTML page in a
browser. Each reviewer starts independently, enters their own identity, records
watched coverage and exports their own JSON. No reviews are uploaded or saved
automatically. Resume only your own export.

First judge visible threatening cues from the preceding footage, then inspect
the outcome to mark first contact. A forceful shove already counts as physical
contact. An original UBI fight boundary is not a verified contact timestamp.
Use `uncertain` or `already_in_progress` when first contact is not established.
Record two reviewers' timing disagreements honestly. Adjudication requires new
review versions; never edit another review to manufacture agreement. Import
requires exact semantic agreement; notes can differ. Reviewer IDs and attestations
cannot authenticate actual human independence.

The independent record fields are:

- `coverage_s`: actually watched original-video intervals.
- `contact_state`: confirmed_visible / not_observed / uncertain / already_in_progress.
- `contact_s`, `contact_personally_observed`, `contact_not_from_dataset_boundary`:
  direct-observation evidence for confirmed first harmful contact.
- `contact_review_complete`: whether first-contact/no-contact review is complete
  for the stated coverage. No-contact negatives require three seconds of follow-up.
- `physical_intervals_s` and `physical_review_complete`: exhaustive physical labels
  within watched coverage; otherwise absent intervals do not imply a negative.
- `cue_intervals_s`: reviewed threatening cues strictly before contact.
- `verbal`: intervals with start_s, end_s, language (si/ta/en), and label
  (threat/insult/non_aggressive/uncertain). Label the actual audible hostile span,
  not a whole utterance merely because its final words become threatening.

```powershell
& $RCFPython -B -m src.response_forecast prepare `
  --manifest outputs/rcf_review_pilot_v1/cohort.json `
  --reviews C:\reviews\reviewer_A.json C:\reviews\reviewer_B.json `
  --extract-missing --frames 91 --out-dir outputs/rcf_prepared_v1
```

Preparation saves original submissions, consensus/disagreement status and source
hashes inside metadata. It writes fit/dev arrays only and reports readiness.
Blank, single-review, AI, weak and disputed labels cannot become training targets.
There are currently **zero independently verified RCF training examples** until
real reviewers complete this process. Training refuses a role without both
usable positive and negative supervised examples.

## Core cohort and public-data inventory

Create a new manifest with schema `c3_response_forecast_v1` and a `sources` list.
Each source requires source_id, media, source_sha256, source_group, bounds_s and
role. Media/cache paths may be absolute or relative to the manifest. Use original
recording timestamps. Optional fields: pose_cache, speech_cache, speaker_groups,
kind (`video` or `speech`), purpose (`contexts` or `normal_hours`).

The parent source_group must identify the full film/recording/incident, not just
a downloaded excerpt. Provide shared speaker_groups for speech pilots. Renamed
content, shared parent recordings and speakers cannot cross roles; overlapping
excerpts of identical media cannot inflate evaluation time. Exact hashes alone
cannot discover every re-encoded duplicate: maintain the parent-recording ledger
and perform the existing perceptual/source audit before locking the cohort.

For fresh external sources, declare outcome_stratum (`contact` or `control`) and
run the deterministic seed-73 split before exporting forms:

```powershell
& $RCFPython -B -m src.response_forecast split --manifest data/my_external_sources.json --out-dir outputs/rcf_split_v1
& $RCFPython -B -m src.response_forecast review-forms --manifest outputs/rcf_split_v1/cohort.json --out-dir outputs/rcf_external_reviews_v1
```

Target 200 reviewed source-separated contexts, approximately balanced, using a
60/20/20 fit/dev/final split. Add two hours of reviewed normal development footage
and ten hours of reviewed normal final footage, marked purpose=normal_hours.
These long recordings are replayed for warning-budget selection/evaluation, not
expanded into the context training arrays. Existing locked UBI test sources are
excluded; old validation sources cannot move into fitting or serve as a fresh
final benchmark. The new final set must use fresh external sources.

Sources to inventory, subject to their actual terms/access:

- UBI-Fights: existing pose-only development material; independently review contact.
- XD-Violence: select genuinely synchronized audio/video and review threat/contact
  timing; preserve publisher test data for its intended evaluation purpose.
- English MuTox and Tamil ADIMA: separate speech pilot sources. Their toxicity or
  profanity labels are not automatically project threat/insult labels.
- Sinhala conversational audio such as SiTa: re-annotate only where suitable
  speech is actually present. Sinhala SOLD is a text-only auxiliary dataset.

Target 100 reviewed utterances per language; use source/speaker-separated roles.
Three-language pilots remain separately reported. Scarce or negative-only data
is reported as insufficient evidence. Never combine unrelated audio and video.
No external corpus, account or download has been silently acquired by this implementation.

## Optional frozen speech features

Install `requirements-rcf-speech.txt` in a separate Python environment compatible
with CPU PyTorch. Do not replace the working C3 environment. Then run this module
from the component directory with that environment's Python. Optional matplotlib
can be installed for the evaluation PNG/PDF plots; CSV/JSON reports always work.

```powershell
python -B -m src.response_forecast speech-cache --media C:\clips\recording.mp4 `
  --start 0 --seconds 30 --language si --download-models --out-dir outputs/rcf_speech_clip_v1
```

Omit --download-models to require already-cached weights. The command uses frozen
faster-whisper small CPU/int8, frozen XLM-R base mean embeddings (768 dimensions)
and 12 acoustic features. It processes one-second updates and the final endpoint.
Native audio is cropped at the cutoff before resampling; PTS gaps are preserved.
Each six-second prefix is transcribed independently. Full-video transcripts are
never filtered retrospectively to supply an earlier prediction. Unsupported,
unintelligible or missing speech stays unavailable.

Set speech_cache on each source before exporting forms, or pass --speech-index
to prepare with a JSON mapping source IDs to absolute speech-cache paths. Caches
must match the exact original recording hash. Verbal labels align to the speech
feature's observation time, not a later pose decision. Language evaluation uses
the latest available causal prefix per reviewed utterance rather than counting
the same cached speech five times per second.

## Fit, compare and freeze

```powershell
& $RCFPython -B -m src.response_forecast train --data outputs/rcf_prepared_v1 `
  --variant full --seed 73 --epochs 40 --out-dir outputs/rcf_full_73_v1
& $RCFPython -B -m src.response_forecast suite --data outputs/rcf_prepared_v1 `
  --epochs 40 --out-dir outputs/rcf_suite_91_v1
```

Variants: stgcn, temporal, simultaneous, no_change, pose_only, full. The ST-GCN
reference reuses the original joint encoder and is retrained against verified
new targets. Temporal/response ablations have matching allocated parameter
budgets. Report active parameter counts and compute differences when interpreting
them. Run the same suite on a separately prepared --frames 48 version to compare
histories on the identical cohort/reviews. --task verbal trains a separate speech
pilot when physical-contact labels are not present.

Defaults: AdamW lr=.001, weight_decay=.0001, batch 16, dropout .2, at most 40
epochs, early stopping patience 6, seeds 73/101/137. Selection uses development
three-second AP (verbal AP for the separate speech task). Loss weights are
forecast 1, physical .3, verbal .3 and matched supervised contrastive .1. Unknown
targets are masked. Speech normalization is fitted on fitting sources only.

The chosen checkpoint stores its development temperature and frozen warning
threshold. Selection JSON is bound to checkpoint/data hashes. Final sources
never enter a training loader. Warning policy is two-of-three decisions, first
warning per episode, five-second cooldown; threshold search uses a fixed 102-point
grid under the development one-false-warning/hour budget. Short contexts cannot
substantiate that budget: budget_supported remains false without two normal hours.

## Evaluate and run a recording

```powershell
& $RCFPython -B -m src.response_forecast evaluate --data outputs/rcf_prepared_v1 `
  --checkpoint outputs/rcf_full_73_v1/model.pt --selection outputs/rcf_full_73_v1/selection.json `
  --out-dir outputs/rcf_full_73_dev_v1
# After all choices are frozen, use --final and optionally --extract-missing.
# Add --reference <baseline evaluation.json> for a paired parent-source bootstrap.
& $RCFPython -B -m src.response_forecast predict --video C:\clips\new_video.mp4 `
  --start 0 --seconds 30 --checkpoint outputs/rcf_full_73_v1/model.pt `
  --selection outputs/rcf_full_73_v1/selection.json --render --out-dir outputs/rcf_prediction_v1
```

Every run requires a new result directory inside C3. Exports include score CSV/
JSON, source/checkpoint provenance, observation masks, research status and optional
annotated playback. FFmpeg, if available, produces browser-friendly H.264; otherwise
the report explicitly identifies the generated mp4v codec limitation.

Final targets: at least .60 event recall for warnings 1–3 seconds before contact,
at most one false warning episode/hour on ten held-out normal hours, at least .10
gain over a matched reference, and a paired source-bootstrap interval supporting
improvement. Unobservable events remain misses. Report window PR, Brier/ECE,
language-specific utterance macro-F1, coverage, warning-state duration and timing.
Model-only timing excludes extraction and ASR and does not establish real-time
early warning. Failed targets remain reportable results, never reasons to retune
on the final set or revise reviewers' labels.

## Novelty and reproducibility ledger

Compare the exact operator against IGFormer/2P-GCN interaction modelling, action
anticipation methods and pre-incident multimodal risk classification. Claim only
the proposed lagged response-change operator and measured ablation evidence, not
the invention of graphs, attention, modality fusion, or aggression prediction.
Preserve all seeds/variants, review disagreement, source selection and failed runs.

```powershell
& $RCFPython -B -m unittest discover -s tests -p test_response_forecast.py -v
```

Tests cover causality, masked data, person swapping, sample history, scene/identity
resets, independent agreement, censoring, leakage, frozen selection, missing
languages and a synthetic one-epoch software smoke check. Synthetic fixtures are
not research training data or accuracy evidence.
