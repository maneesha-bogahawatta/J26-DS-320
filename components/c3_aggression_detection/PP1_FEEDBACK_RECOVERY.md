# Component 03: recovery plan after PP1 feedback

Reviewed on 18 November 2026. This is a proposed research protocol and a local
evidence audit, not a new experimental result or an exhaustive literature review.

## Decision

Keep the working detection, tracking, pose caches, dashboard and old checkpoints.
Rebuild the research definition, supervision and validation around a precise
future outcome. Do not restart the entire application or treat a new model name
as evidence of a research contribution.

The most feasible main study is **short-horizon forecasting of first harmful
physical contact in two-person interactions**. Treat recognition of ongoing
physical violence and recognition of audible hostility as separate tasks. Start
with pose; add synchronized audio as a controlled extension once labels and the
pose experiment work.

## What the local project actually contains

| Evidence inspected | Finding | Use in the recovery |
|---|---|---|
| `PP1_MODEL_PROGRESS.md`, `MODEL_OPTIMIZATION_RESULTS.md`, `MODEL_IMPROVEMENT.md`, `MODEL_RELIABILITY.md` | Existing weak-onset and active-fight experiments; ranking improvements did not justify replacing the guarded default | Preserve as exploratory baselines, with their original cohorts and limitations |
| `DATA_QUALITY_READINESS.md` | The recorded audit has zero strict verified precursor-positive/negative sources or confirmed contact sources | Do not claim verified early-warning performance from those results |
| `src/advanced_data.py::weak_targets` | Separate targets for the first publisher-annotated fight onset within three seconds and current annotated fight activity | A usable weak-label anticipation baseline, not a substitute for independently checked harmful-contact timing |
| `src/pose_sequences.py`, `src/pose_dataset.py::sequence_window`, `src/stgcn_baseline.py::JointOnlySTGCN` | Existing pose/tracking, bounded trailing histories and skeleton encoder | Reuse these modules and compatible caches |
| `src/contact_review.py`, `src/data_quality.py` | Existing cue/contact review, provenance and readiness tooling | Reuse review infrastructure; retain weak, provisional, uncertain and consensus records separately |
| `src/response_forecast/model.py::ResponseChange` and `ResponseForecastNet` | An isolated lagged interaction/change experiment already exists | Evaluate this candidate before inventing another architecture |
| `src/response_forecast/data.py::targets_at`, `trailing_window` | First-contact horizon targets, explicit coverage, two-person histories and unknown-target masks exist | Reuse for the proposed contact-forecasting study |
| `outputs/rcf_start_here_v1/status.json` and `preflight/readiness.json` | 23 review candidates; zero verified labels; no trained checkpoint; fitting and development readiness are false | This is the next annotation pilot, not a trained or validated solution |
| `src/response_forecast/speech.py`, `RCF_NET.md`, implementation status | Optional frozen speech adapters exist; their packages/weights have not been installed/downloaded by the recorded implementation; no validated speech results | Audio is an unevaluated extension, not completed early prediction |
| `dashboard/backend/`, `dashboard/frontend/` | Shared dashboard and C3 integration already exist | Keep the interface and later display genuinely measured forecast results |

The default checkpoint was read and its SHA-256 remains
`954559460c10b85c25b532b5f7aa7d28edb141f38b308ebaeb199aca6c4d7820`.
The working tree already contained RCF-related changes before this review; they
were not overwritten. No training, dependency installation or runtime change was
performed for this plan. Existing test counts are historical reports, not tests
rerun during this review.

## Turn the panel feedback into a testable study

| Panel concern | Required correction | Evidence to present next |
|---|---|---|
| The prototype mainly recognizes ongoing fights | Set the outcome to future first harmful contact; exclude incident frames from forecast inputs | A timestamped example whose input ends before contact, plus evaluation across all eligible encounters |
| Early aggression is not clearly defined | Separate observable threatening cues, future contact and ongoing physical violence | A short annotation rubric with positive, harmless-lookalike and uncertain examples |
| Research questions and methodology are unclear | Specify one main comparison and two supporting questions below | A fixed experiment/ablation table and data-role manifest |
| Literature review and research gap are weak | Compare recognition, anticipation, interaction modeling and multimodal pre-incident work | An expanded literature matrix; the seed list below is a starting point |
| Validation is unsuitable | Measure pre-contact event recall, false warnings/hour, coverage and uncertainty on unseen sources | Frozen policy, source-separated benchmark and continuous normal recordings |

### Main research question

Does explicitly modeling changes in the interaction between two people improve
warnings one to three seconds before first harmful physical contact, compared
with a pose-only temporal/ST-GCN reference, at the same false-warning budget?

Supporting questions:

1. How do observation history, missing-joint coverage and track continuity affect
   warning recall and abstention?
2. Where genuinely synchronized audio is available, does past-only audio add
   measurable benefit over pose alone on the same encounters?

These are questions to test. A positive answer, a particular accuracy, and
scientific novelty are not established by the code.

### Scope and labels

- Main scope: first harmful strike, forceful shove, kick or harmful grapple
  between two people. A forceful shove already begins the physical event; a
  warning after that shove is not a warning before the first harmful contact.
- Exclude shootings and unrelated security events from the claimed task. State
  the two-person restriction and report crowds/poor observation as unsupported
  conditions rather than silently presenting broad surveillance coverage.
- Record visible cues such as an approach toward the other person or a raised
  striking arm descriptively. None of these alone proves aggression or intent.
- Keep harmless close interactions, animated conversation, hugging and rapid
  nonviolent movement as challenging controls, where suitable footage exists.
- Include sudden attacks and encounters without obvious precursors. Selecting
  only easily predictable fights would bias the result.
- Keep hidden/ambiguous first contact and already-in-progress recordings
  separate. A publisher's binary boundary can locate a candidate for review;
  it is not automatically the project's independently confirmed contact time.
- Do not require a reviewer to see a threatening cue merely because a later
  fight occurs. Cue description and later physical outcome are separate labels.

### Exact prediction target

At cutoff `t`, use only video/audio available at or before `t`. Estimate whether
the first confirmed harmful contact occurs within the next 1, 2 and 3 seconds.
These are cumulative horizons; within-three-second risk includes closer events.
The main warning metric is stricter: the warning must occur **1–3 seconds before
contact**, not simply anywhere before or during the fight.

Illustration only, not a project annotation: contact at 10 s; an input ending at
8 s can support a two-second lead. An input containing the contact at 10 s cannot
be used to claim that lead. Future footage may establish the offline target,
but must never enter the input or its feature preprocessing.

Negative targets require reviewed follow-up covering the relevant horizon.
Missing follow-up, uncertain contact and unknown labels stay masked. Current
physical activity has its own label and cannot be relabeled as a precursor.

## Literature foundation and a defensible proposed contribution

This targeted search located the following primary sources. It does not replace
the more comprehensive review requested by the panel. Record each paper's task,
input cutoff, outcome definition, split unit, metrics and limitations; follow its
references and newer citing work before making a final novelty claim.

| Primary source | Why it matters here |
|---|---|
| [Blunsden and Fisher, Pre-fight Detection, 2009](https://www.research.ed.ac.uk/en/publications/pre-fight-detection-classification-of-fighting-situations-using-h/) | Pre-fight recognition predates this project; do not claim the general idea is new. The institutional record identifies hierarchical AdaBoost; inspect the full manuscript before detailed methodological comparisons. |
| [Yan et al., ST-GCN, AAAI 2018](https://arxiv.org/abs/1801.07455) | A foundation for learning spatial/temporal skeleton patterns for action recognition. An ST-GCN backbone alone does not establish anticipation. |
| [UBI-Fights authors' dataset/code](https://github.com/DegardinBruno/human-self-learning-anomaly) | Provides 1,000 videos and frame annotations. Those existing labels are useful data; the project's additional contact/cue verification is a different requirement. |
| [Wu et al., Not only Look, but also Listen, ECCV 2020](https://roc-ng.github.io/XD-Violence/) | Audio-visual violence detection and weak labels are already established; this is also a potential synchronized-media source. |
| [Girdhar and Grauman, Anticipative Video Transformer, ICCV 2021](https://facebookresearch.github.io/AVT/) | Models past observations to anticipate future actions. Its action benchmarks are not this project's physical-contact benchmark. |
| [Pang et al., IGFormer, ECCV 2022](https://arxiv.org/abs/2207.12100) | Models interaction between body parts. Graphs, interaction attention and body-part representations cannot be claimed as new by themselves. |
| [Li et al., 2P-GCN](https://arxiv.org/abs/2208.06174) | Models intra-body and inter-body correlations; compare the proposed response operator against existing two-person modeling. |
| [Cao et al., video anomaly detection and anticipation, CVPR 2023](https://arxiv.org/abs/2305.13611) | Establishes surveillance anomaly anticipation and an associated benchmark; general anticipation is not an unstudied task. |
| [Penchala et al., Can We Anticipate Violence?, September 2026 preprint](https://arxiv.org/abs/2609.40014) | Studies pre-incident risk classification using face, audio and pose-derived motion. Its clip-level findings are relevant prior art, not a performance target transferable to this project. |

Proposed contribution to investigate: a compact, confidence-aware **lagged
interaction-change** model, evaluated specifically for first harmful-contact
warnings at fixed horizons and a controlled continuous false-warning rate.
This formulation is a research proposal, not a verified literature gap. Compare
the exact operator and protocol with the closest papers before describing it as
novel. Adding YOLO, ST-GCN, attention or audio is insufficient as a novelty claim.

The existing `ResponseChange` compares earlier observations of one person with
later available observations of the other at 0, 0.2, 0.6 and 1.0 s lags, and
compares recent relations with an earlier reference period. This measures motion
relationships; it does not prove that one person caused another's response or
reveal intent. Tests and ablations must separate that proposal from simpler
interaction and temporal pooling methods.

## Data plan: reuse before collecting more

1. Start with the existing **23-candidate** review pack in
   `outputs/rcf_start_here_v1/review.html`, not a duplicate annotation application.
   Its weak-folder strata are not final labels. Some candidates may remain
   unusable after honest review.
2. Review preceding behavior before inspecting the outcome when describing
   cues, then independently identify contact and reviewed follow-up. Preserve
   original-video timestamps, source identity and both raw reviewer exports.
3. The current strict loaders require two independent attested reviews with
   agreement. If only the project owner is available today, their notes remain
   single-review/provisional; do not fabricate a second reviewer or bypass the
   readiness guard. Arrange an independent review round before a strict claim.
4. A separate experiment using the existing publisher-onset labels can continue
   without new reviews. Use the existing weak-label modules, original roles and
   explicit weak target definition. Report **publisher-onset anticipation** and
   keep it separate from confirmed harmful-contact prediction. Do not feed it
   into the strict RCF/verified-label pipeline.
5. Reuse authenticated development pose caches when their timestamp range and
   preprocessing match. Existing short histories do not supply a full six-second
   observation window. Re-extract only the longer development contexts needed;
   never turn padding into observed history or copy from another track.
6. After the pilot, extend toward the already documented planning target of 200
   source-separated encounters, with contact cases and non-escalating controls.
   This is a collection target, not evidence that 200 examples guarantee adequate
   power. Reassess using source counts, event counts and uncertainty.
7. Keep the locked 791/141/68 UBI roles unchanged. Do not move validation into
   fitting or touch locked test media for tuning. The repeatedly inspected old
   validation cohort cannot become a fresh independent final result. A new
   external final cohort needs a parent-recording/duplicate audit and sealing
   before model selection.
8. For audio, inventory suitable original fighting/control recordings with
   synchronized sound, for example from the allowed development portion of
   XD-Violence. Exclude unrelated event classes from the claimed task. Native
   speech, missing audio, music, dubbing and intelligibility need separate flags.
   Do not attach unrelated speech corpora to a video as if they were synchronized.

## Minimum experiment sequence

Use the same target labels, source roles, eligible cutoffs and observation history
for the compared models. Preserve the current supported checkpoint; train new
research checkpoints only when the declared dataset is ready.

| Experiment | Purpose |
|---|---|
| No-warning / prevalence reference | Show that the imbalanced task is not solved by ordinary accuracy |
| Simple temporal reference and retrained ST-GCN reference | Establish the value of the same past-only pose information on the new target |
| Simultaneous interaction variant | Check whether lagged relationships add value |
| No-change variant | Check whether comparison with earlier behavior adds value |
| Pose-only full response-change variant | Test the proposed visual contribution |
| Audio-only and pose-plus-audio, on the same synchronized subset | Measure audio's additional value without changing the compared cohort |

Compare short and longer histories only when real frames support them. Record
feature availability and abstention. Use fitting-only normalization and class
weights, development-only epoch/threshold selection, and the existing three seeds
73/101/137 for the main comparison. Freeze choices before final evaluation.

Start with one feasible audio language/domain rather than making a three-language
claim without qualified labels. The existing speech adapter is optional. Hostile
speech recognition is not proof of future physical contact. Impact sounds at or
after contact cannot support a pre-contact warning; full-recording transcripts
must not be filtered retrospectively to manufacture past-only speech features.

## Validation that addresses the feedback

- Primary: fraction of all eligible confirmed contact events receiving a warning
  1–3 s beforehand, at a development-selected warning policy. No-pose events
  remain misses; report uncertain/unobservable ground truth separately.
- Continuous normal recordings: false warning episodes per reviewed camera-hour,
  merged by original recording to avoid counting repeated excerpts as extra
  exposure. Balanced eight-second clips cannot establish this quantity.
- Keep the existing planning budget of at most one false warning/hour as a
  target, not an achieved result. The documented two development normal hours
  and ten independent final hours are collection targets; report uncertainty
  and the actual exposure obtained.
- Secondary: window Precision, Recall, F1, PR-AUC/AP and AUROC, plus event-level
  counts, qualifying lead-time distribution, late warnings and misses. State
  labels, thresholds, source counts, class balance and pose coverage every time.
- Use source/parent-recording bootstrap intervals. Overlapping windows are not
  independent videos. A source-separated small pilot remains a pilot.
- Distinguish the existing strict cue-conditioned evaluator from the RCF
  first-contact evaluator; their target populations/denominators differ. Do not
  combine their metrics into one headline.
- Report replay lead separately from delivery lead. For a live claim, measure
  `contact time - warning delivery time`, including capture, pose/tracking,
  audio, model and confirmation delay. Offline pre-contact scores do not prove
  a warning arrives in time on the actual computer.

## Next deliverables, in order

1. A supervisor-reviewable one-page scope, these research questions, a contact/cue
   rubric and the expanded literature matrix. Resolve the proposed contribution
   before another large training sweep.
2. Honest pilot annotation exports and a readiness report. If independent reviews
   are unavailable, deliver the provisional pilot and separate weak-onset study
   instead; strict performance stays blocked.
3. A source-separated main cohort with adequate prehistory, controls and reviewed
   normal exposure; a frozen experiment manifest and evaluation plan.
4. Matched baseline/ablation results with uncertainty, followed by an authentic
   dashboard demonstration showing evidence cutoff, warning time, contact time,
   pose/audio availability and remaining limitations.

No code or model can replace unknown contact timing with verified observations.
Equally, missing those annotations does not erase the completed engineering.
The correction is to make the scientific claim match the available evidence and
then obtain the evidence needed for the stronger forecasting claim.
