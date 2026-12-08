# Component 03: physical-fight anticipation using published labels

Research proposal reviewed on 18 November 2026. This is a proposed experiment,
not a trained model, an accuracy result, or an established novelty claim.

## Recommended decision

Continue with **short-horizon anticipation of publisher-annotated physical-fight
onset**, using existing temporal annotations. New manual cue/contact annotation
is not a prerequisite for this benchmark task. Keep the previous strict
first-harmful-contact protocol as a separate, stronger claim that these labels
alone cannot validate.

Do not rebuild the dashboard or discard the pose pipeline. Add an isolated
research experiment using frozen RGB video representations and the existing
pose/quality evidence. Use Google Colab or Kaggle GPU where dataset terms permit.
Keep the current default checkpoint unchanged.

**Proposed title:** Anticipating Physical Fights from Pre-Onset Behaviour:
Scene-Controlled Learning with Frozen Video Features.

**Plain-English question:** Can the system recognise a change in an interaction
before a fight starts, rather than simply recognising a place or recording in
which a fight is likely?

## What was confirmed in this project

- `src/advanced_data.py::weak_targets` already defines a weak first-onset target
  within three seconds and a separate current-fight target. This project does
  have an anticipation objective; its current evidence is insufficient to claim
  reliable early warning.
- `PP1_MODEL_PROGRESS.md` reports only 13 represented validation sources in the
  historical 224-window archive. Those overlapping windows are not 224
  independent encounters. The active-fight baseline has Precision 0.4231,
  Recall 0.2157, F1 0.2857 and AUROC 0.5341 on that archive. These are **ongoing
  fight** metrics, not one-to-three-second anticipation results.
- The readout experiment improves active ranking to AUROC 0.6961 but has F1
  0.2571 at its exploratory reference threshold. Its onset weights are unchanged;
  a different onset threshold is not a new onset model.
- `DATA_QUALITY_READINESS.md` records 163 development pose-cache sources, with
  147 train and 16 validation caches. It records 932 parsed non-test annotation
  files and no test-source annotation files opened in that audit.
- The source roles remain 791 train / 141 validation / 68 locked test. Existing
  short cached histories cannot be stretched into genuine eight-second histories.
- YOLO11n-Pose, ByteTrack, COCO-17, visibility/estimation masks, causal pose
  preprocessing, ST-GCN, candidate-policy diagnostics and the original shared
  dashboard are reusable work.
- The optional RCF/speech work is an untrained experiment, not evidence of an
  audio-based or first-contact forecasting result.

These findings support expanding the usable source cohort, adding RGB evidence
and improving the evaluation target. They do not prove that any one factor
caused the existing low scores.

## Dataset decisions: suitable means suitable labels, not simply a newer name

| Dataset | Verified publisher information | Proposed role and restriction |
|---|---|---|
| Existing UBI-Fights | Local project has 1,000 sources and original temporal binary fight annotations | Start now using existing train/validation roles. Expand beyond the small cached cohort. Endpoint remains the publisher's first onset, not independently verified harmful contact. |
| NTU CCTV-Fights | 1,000 untrimmed fight-containing videos; frame-level event starts/ends; 17.68 hours and 2,414 fight instances. Includes 280 CCTV videos. | First additional physical-fight source to request. Useful prehistory and CCTV relevance; actual eligible first-onset count must be measured. It does not supply a complete normal-video cohort. Academic access approval is required. |
| DVD | 500 videos, approximately 2.7 million frames, frame-level violence labels and contextual metadata | Newer supplementary or external validation source after access and scope checks. It is a detection dataset; derived onset forecasting is a new protocol, not its official verified anticipation benchmark. Supervisor-led academic access is required. |
| XD-Violence | 4,754 untrimmed audio-video recordings, approximately 217 hours, weak training labels; official temporal annotations are listed for test | Audio/visual pretraining on permitted training sources, or frozen external evaluation. Do not repurpose its test temporal labels for supervised training or threshold selection. Check physical-fighting scope, audio and duplicate sources. |
| NWPU Campus | Public download links; 305 normal training videos and 242 testing videos; 16.29 hours across 43 scenes; includes scuffle, battering and group conflict | Auxiliary normal-only anomaly-anticipation benchmark, not the main supervised fight dataset. Most anomalous actions are acted. Never move its labelled test events into supervised training. |
| AHB-F | WACV 2025 forecasting paper; official repository still says the dataset is coming soon | Relevant prior art. Do not promise it as a dataset that can be downloaded and trained today. |

Primary sources: [UBI-Fights authors](https://github.com/DegardinBruno/human-self-learning-anomaly),
[NTU release page](https://rose1.ntu.edu.sg/dataset/cctvFights/),
[DVD release page](https://sites.google.com/view/dimitrioskollias/databases/dvd),
[XD-Violence](https://roc-ng.github.io/XD-Violence/),
[NWPU Campus](https://campusvad.github.io/),
[AHB-F release status](https://github.com/snehashismajhi/AHB-F).

### Practical access decisions

Start with UBI now. Request NTU as an additional training/validation source and
reserve DVD for independent transfer evaluation if sufficient eligible footage
and permission are obtained. An alternative allocation is acceptable before any
new dataset is used, but not after looking at its comparative model results.

DVD access must be arranged through the academic lead; it is not an anonymous
instant download. NTU also requires institutional details and acceptance of its
release agreement. NTU's published terms permit a university-computer backup;
they do not establish permission to upload the data to a third-party GPU
service. Obtain clarification before cloud processing restricted data. Do not
publish a public Kaggle copy. No access request, agreement acceptance or download
has been performed here.

The event totals above are publisher dataset totals, not the number of training
positives available for this study. A video starting during a fight is useful
for recognition but cannot create an observed pre-onset anticipation example.

## Closest work and what cannot be claimed as new

| Work | Relevant existing contribution | Consequence for this study |
|---|---|---|
| ST-GCN, AAAI 2018 | Spatial/temporal skeleton action representations | A new ST-GCN checkpoint is not sufficient novelty. |
| AVT, ICCV 2021 | Past-video representations for action anticipation | Causal temporal prediction is established. |
| NWPU Campus, CVPR 2023; TPAMI extension | Surveillance anomaly anticipation and scene-dependent prediction | Neither general anomaly anticipation nor use of scene context is new. |
| Guess Future Anomalies from Normalcy, WACV 2025 | Abnormal-behaviour forecasting from earlier normal interactions and uncertainty-aware modelling | Pre-onset inputs and uncertainty alone are not new. |
| V-JEPA 2.1, 2026 | Released self-supervised video representations; an 80M-parameter ViT-B/16 is available | A suitable frozen feature extractor to test, not an off-the-shelf violence predictor or the research contribution. |
| PULS / Latent Clarity, July 2026 preprint | World-model/semantic anticipation; explicitly investigates scene-prior confounding | Do not claim first world-model anticipation or first scene-bias analysis. Its gated category results are not this project's continuous warning performance. |
| Can We Anticipate Violence?, September 2026 preprint | Pre-incident risk classification using face, audio and tracked-body motion, with source-separated clips | Audio + video + pose fusion and incident-excluded input already exist. Clip classification differs from continuously timed warnings. |
| Uni-DSM, October 2026 preprint | Score-based video anomaly anticipation with self-distillation | Normal-only/self-supervised anticipation is a serious alternative, not a guarantee that generic anomalies identify imminent physical fights. |

Sources: [ST-GCN](https://arxiv.org/abs/1801.07455),
[AVT](https://facebookresearch.github.io/AVT/),
[NWPU extension](https://campusvaa.github.io/),
[WACV forecasting paper](https://openaccess.thecvf.com/content/WACV2025/html/Majhi_Guess_Future_Anomalies_from_Normalcy_Forecasting_Abnormal_Behavior_in_Real-World_WACV_2025_paper.html),
[V-JEPA code and released models](https://github.com/facebookresearch/vjepa2),
[PULS](https://arxiv.org/abs/2607.03558),
[multimodal pre-incident study](https://arxiv.org/abs/2609.40014),
[Uni-DSM](https://arxiv.org/abs/2610.11149).

The 2026 arXiv papers above are treated as preprints unless publication status
is independently established. This is a targeted, current literature search,
not an exhaustive proof of novelty. Same-video contrastive examples also occur
in earlier action-anticipation work; for example,
[ImagineRNN, TIP 2021](https://yu-wu.net/pdf/TIP2020_Anticipation.pdf).

## Research gap, contribution and questions

### Defensible working gap

Physical-fight anticipation needs evidence that an early warning reflects a
changing interaction rather than a persistent recording/scene cue. Existing
clip-level recognition, broad anomaly rankings and selected pre-incident clips
do not, by themselves, establish continuous one-to-three-second warnings under
a controlled false-warning budget on unseen recordings. Published temporal
labels enable this question to be studied without inventing cue annotations,
but pose failures, boundary ambiguity and source overlap must remain visible.

This is a gap to investigate against the closest methods, not a claim that
all prior work ignores temporal change, scene bias or early warning.

### Proposed technical contribution

Investigate a small forecasting head that combines **recent-versus-earlier
past-video change** with optional quality-masked pose evidence, trained with:

1. A censored time-to-onset objective for consistent one-, two- and three-second
   risks.
2. An auxiliary **within-recording near-onset versus far-from-onset risk-ranking
   loss**, intended to discourage a uniformly high score throughout a
   fight-containing recording.

The study's complementary contribution is an evaluation that measures actual
pre-onset warnings, same-recording discrimination, boundary sensitivity, missing
pose coverage, compute delay and cross-dataset transfer together.

Hazard models, ranking losses, feature differences and RGB/pose fusion are not
individually new. The candidate contribution is the specific formulation and
the evidence that it improves this physical-fight anticipation problem. It must
survive comparison with the closest anticipation and scene-control approaches.
If the ranking term does not help, report that result instead of relabelling a
baseline as a novel method. Paper acceptance and a target accuracy cannot be
promised in advance.

### Research questions

- RQ1: Does within-recording temporal-change learning improve event recall
  one to three seconds before annotated onset at the same false-warning budget,
  compared with the same encoder and head without the ranking/change mechanism?
- RQ2: Does RGB evidence improve useful coverage and forecasting when skeletons
  are partly hidden, compared with the existing pose-only reference?
- RQ3: Do gains remain on unseen sources, another dataset and small shifts in
  the publisher's onset boundary?

## Methodology

### 1. Fix the scope and label meaning

Predict the first publisher-annotated **physical fight between people** in a
continuous recording/shot. Exclude shootings and unrelated anomalies. Do not
infer intent or claim that every pre-fight gesture is aggression. Dataset
categories/metadata must support the chosen scope; records of unknown scope
remain separate rather than being automatically labelled physical fights.

The first study uses first onset only. Multiple fight instances are not counted
as independent encounters automatically. Later episodes would need a separate
predeclared reset/washout protocol. Cut videos and already-in-progress events
are ineligible for the primary pre-onset endpoint, and are counted as such.

Publisher labels are valid benchmark supervision with their stated meaning.
They are neither new human cue/contact reviews nor AI-provisional labels. Keep
all these evidence types distinct. The correct claim is **before annotated
fight onset**, not verified prediction before first harmful contact.

### 2. Produce a non-destructive temporal manifest

Reference original source IDs, video/annotation hashes, timestamp conventions,
FPS, label source, split role and usable observation/follow-up coverage. Reuse
the existing UBI parser and source-protection machinery. New adapters should
reference originals and write derived manifests separately.

First count eligible source/events at one-, two- and three-second lead with
four- and eight-second history. Do not substitute a clip filename for an event
label, treat missing annotations as normal, or count repeated windows as new
sources. Preserve genuine hard negatives and no-obvious-precursor events.

At cutoff t, labels may use a later published onset T for supervision. Every
input frame and audio sample must be available by t. Examples:

- T = 10 s, input ends at 8 s: two-second anticipation example.
- T = 10 s, input includes 10.5 s: ongoing recognition, not anticipation.
- A video ending before t + 3 s cannot establish a complete three-second
  negative without explicit censored-target handling.

### 3. Protect data roles and check overlap

Preserve 791/141/68 UBI source roles. Use group-separated fitting and internal
development within locked train for loss weights, histories and alert policy;
the repeatedly used validation cohort is not a fresh independent confirmation.
Reserve the locked test for final evaluation after protocol/model freezing.
Do not decode it now for fitting or case-specific tuning.

Group re-uploads, derivatives and clips from the same recording before any new
split. Check available source IDs/URLs and existing hashes against protected
manifests; audit newly admitted training sources for duplicates. Keep one group
in one role. Where overlap cannot be excluded, report that limitation rather
than advertise independent cross-dataset transfer. Foundation-model pretraining
overlap is another disclosure unless the encoder's corpus can rule it out.

### 4. Use a frozen video foundation encoder, not a foundation-model training run

Start with the released V-JEPA 2.1 ViT-B/16, freeze it, and cache pooled features
from trailing video windows. Its 80M-parameter backbone is more practical to
probe than training a billion-parameter model. A small causal temporal head
learns the task. The pretrained representation does not itself establish
violence forecasting.

An encoder may attend bidirectionally **inside an entirely past-only window**.
It must not create a feature for cutoff t using a full recording, a centred
window, later frames, full-video normalisation or a future-fitted tracker.
Cache identities must include the exact frame timestamps and extraction config.

Run a one-source GPU/memory/latency smoke test with the official processor
before a full extraction job. Batch size, supported temporal sampling, peak
memory and processing speed need measurement on the actual Colab/Kaggle GPU.
No training-hour or T4-memory guarantee has been measured here. Save pooled
features and resume manifests so interrupted sessions do not force a restart.

### 5. Model change and preserve evidence quality

Compare a recent past window with an earlier past reference of matched duration.
Provide recent features, feature differences and observation-availability masks
to the temporal head. Ablate a direct recent-feature-only head using the same
encoder so gains cannot be attributed only to changing the backbone.

Reuse YOLO/ByteTrack and existing causal pose/interaction features. Give observed,
estimated and missing joints their actual masks. A missing wrist is not zero
motion. Do not fill across people, identity changes, resets or long gaps.
RGB-only and RGB-plus-pose variants must be evaluated on the same eligible
source timeline, with pose coverage and abstention reported. Do not drop poor
pose cases to make a fused model appear better.

Training pairs come from the same fitting recording: a pre-onset cutoff inside
the forecast horizon and an earlier cutoff outside it, with matched input
duration and known targets. This gives the loss less opportunity to win using
the background alone. The earlier clip is **far from annotated onset**, not a
new verified calm/aggression label. Do not impose monotonically increasing risk
on every moment, or assume every attack has a visible buildup. Reweight sources
so long videos and numerous overlapping windows do not dominate fitting.

### 6. Predict time-to-onset instead of reusing current-fight scores

For future bins (0,1], (1,2] and (2,3] seconds, let h_k be the conditional hazard
of onset in bin k given survival to that bin and observations through t.
Cumulative risk is:

    risk_within_H = 1 - product(1 - h_k, k = 1 ... H)

This makes one-, two- and three-second outputs consistent by construction.
Apply event likelihoods or censored survival likelihoods only where follow-up
is known. No-event supervision requires the relevant observed interval. Exclude
already-active/post-first-onset time from this forecasting target. A separate
current-fight output may be retained for recognition, with separate metrics.

Add the within-recording ranking term as an explicitly ablated auxiliary loss;
choose its weight on internal development sources only. The same training,
cutoffs and model capacity should be used for the loss-disabled reference.

### 7. Treat audio as a controlled second stage

Audio is useful to test where original synchronized sound exists. Start with
past-only acoustic features/embeddings, rather than expensive transcripts and
an assumed language-based intent detector. Compare on the **same audio-eligible
recordings**, and evaluate a missing-audio fallback.

Do not infer ground truth from shouting, a speech transcript or an audio-model
score. Detect dubbed/music-only/misaligned or missing tracks where possible and
retain uncertainty. XD training video-level labels do not magically become
precise training onset labels. A small audio extension may use a permitted,
temporally annotated training source if its audio is actually available, or
use separate weak/self-supervised pretraining. Its test temporal labels remain
untouched until final external evaluation. Audio is optional; it should not
block the main visual experiment.

## Minimum experiment and ablation plan

| Experiment | Purpose |
|---|---|
| Existing frozen pose/ST-GCN | Historical reference; rescore under the new publisher-onset protocol separately from old active-fight tables |
| Frozen video encoder + direct small forecasting head | Stronger RGB baseline; isolates benefit of video features |
| Same encoder + recent/reference change + hazard head, ranking disabled | Controls architecture and target representation |
| Previous row + within-recording ranking | Main loss contribution test |
| Main method + existing masked pose features | Tests complementary pose evidence and partial-occlusion behaviour |
| Main method with audio, if eligible paired data exist | Optional extension, not required to claim the main experiment is complete |

Include a static-frame/scene control and temporal-order perturbation diagnostic.
Comparable performance from static context would undermine a behavioural
anticipation claim. Feature shuffling alone is a diagnostic distribution shift,
not proof of causality. Use three seeds for trained heads; cache the unchanged
encoder outputs once. Record parameter count, GPU type, configs and all failures.

## Evaluation that directly answers the panel

**Primary endpoint:** proportion of eligible first-onset events with a warning
issued **1-3 seconds before published onset**, at a predeclared false-warning
budget. Also report recall at at least one, two and three seconds and a full
recall-versus-false-warnings/hour curve. Do not call a post-onset alert early.

For streaming evaluation, create predictions throughout recordings rather than
only at known event-centred cutoffs. Freeze threshold, persistence and cooldown
on internal development data. Use one-to-one event matching and report late,
duplicate and out-of-window alerts. Do not claim success merely because one of
many continuously high scores falls in the early band.

Report all of the following:

- Eligible sources/events, excluded reasons, positive/negative cutoffs and
  **unique normal camera-hours**. Keep unknown intervals out of exposure.
- End-to-end event Recall, Precision and F1; window Precision/Recall/F1,
  confusion counts, AUROC, AP and explicitly named PR-AUC implementation.
- False warnings per unique annotated normal hour, plus alert burden over
  other non-target time. Test on complete negative recordings as well as
  far-from-onset portions of fight-containing videos.
- Lead-time distribution and median lead among detected events, alongside
  missed-event counts. A high median on a tiny detected subset is insufficient.
- Pose-quality coverage, forecast availability, conditional metrics and
  end-to-end metrics counting unavailable eligible events as misses.
- Source/recording-group bootstrap uncertainty intervals; do not bootstrap
  overlapping windows as independent cases. Report per-dataset/camera strata.
- Runtime including video decode, feature extraction, model, persistence and
  output delay. A two-second clip-time lead may be useless if compute takes
  longer than two seconds. Report effective delivery lead and offline-only
  performance separately. Recorded replay cannot establish live latency.
- Calibration diagnostics using development-only calibration, where feasible;
  do not display a raw sigmoid value as an established probability.

Specify a primary operating budget before results; 1 false warning/hour can be
a study target, **not a promised result**. If normal exposure is too small, use
uncertainty intervals and state that low-FAR reliability is unestablished.
Failure to meet the budget is a valid result, not permission to retune on test.

Test boundary sensitivity with prespecified shifts such as 0, +/-0.25 and
+/-0.5 seconds. These are robustness assumptions, not claims about the true
physical-contact time. Keep official boundaries unchanged. A future
soft-boundary training variant must remain a separate ablation with its
assumed jitter distribution recorded, never a fabricated human correction.

## Go/no-go sequence

1. **Data feasibility:** count eligible UBI sources/events and normal exposure
   from permitted train/development data; retain access status for extra data.
   If insufficient prehistory exists, report it before costly training.
2. **Representation feasibility:** one-source past-only extraction, timestamps,
   memory, restart and prediction replay checks on the actual GPU.
3. **Baseline experiment:** RGB head versus existing pose reference on a shared
   publisher-onset cohort. Do not confuse old active-fight AUROC with this result.
4. **Contribution experiment:** matched-capacity loss/change ablations, three
   seeds and scene controls. Keep a complete experiment log.
5. **External confirmation:** freeze everything before permitted held-out
   dataset/test evaluation; publish both successes and failures by subgroup.
6. **Optional audio:** proceed only if label roles, synchronization and paired
   evaluation can be maintained. Do not delay the main study for transcripts.

This sequence can start with already-labelled UBI without two new reviewers.
It cannot guarantee that every physical attack is predictable or that published
fight boundaries equal first harmful contact. If a future paper needs that
stronger endpoint, genuinely suitable contact annotations would be necessary.

## Deliverables and preservation for this review

This review produced this proposal only. It did not train a model, install
packages, download datasets, submit agreements, alter a threshold or change
dashboard/teammate code. No new runtime or frontend test result is claimed.
The existing default model, datasets, original annotations and pose caches are
preserved. No commit or push was performed.

Previous strict-contact plans remain useful for a different endpoint. Their
zero-reviewed-label blocker must not be presented as a universal blocker for
legitimate research using publisher-annotated fight onset.
