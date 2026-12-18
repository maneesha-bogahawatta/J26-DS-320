# Component 03: multi-camera early-aggression research blueprint

Reviewed on 19 November 2026. This document is a proposed protocol and
implementation plan. It records no new trained model, prediction score, dataset
download or multi-camera result.

## Decision in one sentence

The main Component 03 study is **uncertainty-aware early prediction of
publisher-annotated physical-fight onset from continuous CCTV**, with a
multi-camera layer that carries risk across a camera handover only when the
identity association is sufficiently reliable.

This is not a claim that the system identifies a person. Every identity is an
anonymous, temporary tracking identifier.

## Scope: three components, three separate responsibilities

| Layer | Owner | Input | Output | What it must not claim |
|---|---|---|---|---|
| C2 | Predictive loitering component | One camera stream | camera-local tracked boxes/IDs and `suspicious_loitering` events | that loitering proves future violence |
| C3 | Aggression research component | A camera-local track or interacting pair, past video and pose quality | current-fight score and 1/2/3 second publisher-onset risk | identity, intent, or a verified first-contact prediction |
| Research handover layer | New C3-side integration module | camera-local tracks from adjacent cameras | an anonymous global-track hypothesis with association confidence | a cross-camera association when its confidence is low |
| Dashboard | Shared system | independent C2/C3 events and evidence | an operator-review queue | a fusion priority as a confirmed violence event |

Do not merge C2 and C3 into one model. Loitering and physical-fight anticipation
have different targets, time scales and false-alarm behaviour. Keep C2 output as
independent context for operator prioritisation, not as a C3 training label,
ground truth or automatic violence confirmation.

The existing C3 adapter already supports the correct single-camera ownership:
`src/shared_adapter.py::C3UpstreamAdapter` accepts upstream boxes/track IDs,
optionally estimates pose once, and keeps a distinct C3 model state per camera.
It must not share an RNN/temporal state between cameras. The existing dashboard
contract also preserves `camera_id`, anonymous `track_id`, related tracks and
evidence fields. The shared `shared/schemas/event_schema.py` must not be changed
without the team.

## Exact problem statement

At a time t, observe only camera frames, poses and tracker records available at
or before t. For an interacting pair currently visible in camera c, predict the
probability-like *research risk* that the first **publisher-annotated physical
fight onset** occurs within the next 1, 2 or 3 seconds. If the same anonymous
track moves from camera a to camera b, carry the recent risk history only when a
camera-topology, time and appearance association is accepted. Otherwise start a
new local track and do not invent continuity.

The primary claim is before **annotated fight onset**, not before human-verified
first harmful contact. Current-fight recognition remains a separate output.
Shootings, fires, weapons and general anomaly classes are outside this study.

## Defensible research gap

Many violence systems recognise an ongoing fight after it appears. Existing
action/anomaly anticipation research shows that future-event prediction is
possible, while recent work also shows that static scene cues and an
information-rich camera view can dominate a prediction. Multi-camera tracking
research primarily measures identity association, not whether a risk score should
be safely carried through an uncertain handover.

The specific gap tested here is:

> There is insufficient evidence that continuous short-horizon physical-fight
> warnings remain reliable when people are occluded, leave one CCTV view and
> reappear in another. A practical system needs to distinguish genuine
> interaction change from scene/view shortcuts, and must abstain rather than
> transfer risk through an unreliable cross-camera identity match.

This is not a claim that no one has studied violence prediction, multi-view
action recognition, scene bias or multi-camera tracking. It is a narrower,
testable combination of these problems.

Relevant evidence:

- [NTU CCTV-Fights](https://rose1.ntu.edu.sg/dataset/cctvFights/) supplies
  untrimmed physical-fight video with frame-level event boundaries, but is not
  a synchronised multi-camera fight benchmark.
- [NWPU Campus](https://campusvad.github.io/) establishes anomaly anticipation
  and includes scuffle/battering/group-conflict classes, but it is not a
  cross-camera physical-fight dataset.
- [PULS](https://arxiv.org/abs/2607.03558) explicitly tests scene-prior
  confounding in anomaly anticipation. The study must therefore include a
  scene control, not merely report AUROC.
- [DTSF, Pattern Recognition 2026](https://doi.org/10.1016/j.patcog.2026.113055)
  studies static and view-information bias in multi-view action recognition.
  Multi-view fusion by itself is not a novel contribution.
- [GMT, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhen_GMT_Effective_Global_Framework_for_Multi-Camera_Multi-Target_Tracking_CVPR_2026_paper.pdf)
  is current multi-camera multi-target tracking work. Global tracking is not
  a new claim for this project.
- [CHI3D](https://ci3d.imar.ro/) provides multi-view close-contact data and
  accurate 3D skeleton/contact annotations, but it is controlled interaction
  data, not surveillance fight anticipation.
- [WNMF](https://www.ntu.edu.sg/rose/research-focus/datasets) supplies
  real-world 15-camera cross-camera trajectories, but no physical-violence
  target is described by its release page.

## Proposed novelty

The proposed contribution is **not** a new YOLO tracker, V-JEPA backbone,
ByteTrack configuration, audio model, or a rule saying loitering leads to
violence. The proposed contribution has two linked parts.

### Contribution A: scene-controlled interaction-change forecasting

Use the same recording to contrast an earlier past-only interaction window with
a recent past-only window approaching the published fight boundary. Train a
small causal hazard head to predict onset in 0-1, 1-2 and 2-3 second bins.
An auxiliary within-recording ranking loss favours a higher near-onset risk than
the matched earlier window. This reduces the opportunity to classify a recording
as dangerous simply because of its background.

The method must be compared with a matched-capacity direct forecasting head using
the same frozen video encoder. If the contrast/ranking loss does not improve
event-level results, it is not a contribution and must be reported honestly.

### Contribution B: uncertainty-gated cross-camera risk continuity

For a possible handover between local track (camera a, local ID i) and local
track (camera b, local ID j), compute an association score from only:

1. permitted camera-topology transition and travel-time range;
2. past-only timestamp compatibility;
3. person appearance/ReID embedding similarity;
4. exit/entry-zone geometry when camera calibration or zone mapping exists;
5. local track quality and identity-switch flags.

Use a three-way decision, chosen on development data before test evaluation:

| Decision | Association condition | Risk handling |
|---|---|---|
| accept | score exceeds high threshold and no conflict | Create a new anonymous global-track hypothesis; transfer only a decayed risk history and provenance |
| defer | score is between thresholds, or data quality is weak | Do not fuse scores; display a possible link only for operator review |
| reject | score below low threshold, impossible time/topology, or conflict | Start a new global track; never transfer C3 risk |

Risk decays during an accepted gap. A risk score is never copied unchanged to a
new camera, never carried across a long gap, and never used to choose the
identity association. This avoids circular reasoning: “the high violence score
proves these are the same person.”

Novelty is conditional on experiments showing that this uncertainty-gated policy
reduces harmful false continuity compared with naive `max`, `mean` or always-link
fusion. The paper claim must say *proposed and evaluated*, not *first-ever*.

## Research questions and hypotheses

| Question | Testable hypothesis | Evidence required |
|---|---|---|
| RQ1: Does interaction-change learning improve early warning? | It improves event Recall in the 1-3 second band at a fixed false-warning budget over the same encoder without the auxiliary loss. | Group-separated event evaluation, three seeds, source bootstrap intervals. |
| RQ2: Does RGB plus pose improve robustness to occlusion? | It improves end-to-end coverage/recall or safely abstains where pose-only input fails. | Same eligible timeline, pose-quality strata and ablation. |
| RQ3: Does uncertainty-gated handover preserve useful risk without false continuity? | It improves cross-camera continuity only on accepted associations and has lower wrong-link propagation than always-link baselines. | MTMC association metrics plus risk continuity metrics. |
| RQ4: Does loitering provide safe operational context? | C2+C3 priority may improve operator ranking, but does not alter C3 violence accuracy or create a violence label. | Separate fusion audit and false-priority analysis. |

Never claim an RQ hypothesis is true before the experiment.

## Data plan: do not pretend one dataset answers all questions

| Task | Best available source | Correct use | Limitation |
|---|---|---|---|
| Main fight-onset training/evaluation | Local UBI-Fights, then authorised NTU CCTV-Fights/DVD | publisher-annotated onset, source-separated evaluation | no synchronised camera views for the same event |
| Cross-camera association | WNMF or another authorised MTMC dataset | track handover/identity evaluation only | it does not validate violence prediction |
| Multi-view contact/occlusion stress test | CHI3D or Hi4D | view/occlusion/pose and contact representation analysis | controlled interactions, not natural CCTV aggression |
| Audio extension | XD-Violence where permitted | separate, past-only modality ablation | weak labels and category mismatch; not the main endpoint |
| Full end-to-end multi-camera fight study | Synchronously recorded, consented multi-camera footage with known camera topology and onset labels | final validation only | not currently available |

There is no honest way to claim a multi-camera early-violence improvement without
some synchronised multi-camera interaction/fight evidence. Until such data are
available, keep RQ1/RQ2 as the main publishable study and RQ3 as a separately
validated tracking/risk-continuity module. Do not fabricate camera pairing by
placing unrelated single-camera fight clips beside each other.

## Exact implementation plan

### Phase 0: freeze contracts and establish baselines

1. Preserve `shared/schemas/event_schema.py`, existing C2 code, the dashboard
   and C3 default checkpoint. No shared contract changes are required.
2. Create a C3 research-only manifest for each source: `source_id`, source
   group, camera ID, local track ID, frame timestamp, original annotation hash,
   camera topology version and feature-cache version.
3. Re-run the current C3 baseline under the new publisher-onset protocol on
   train/development roles only. Keep current-fight and future-onset metrics
   separate.
4. Pre-register the 1/2/3-second horizons, threshold-selection split, alert
   persistence/cooldown and false-warning budget before opening locked test.

### Phase 1: build the single-camera early-prediction study first

1. Reuse the UBI temporal annotation parser. Construct only past-ended video
   windows. At cutoff t, any future frame, centred crop, full-video normalisation
   or future tracker state is forbidden.
2. Use frozen V-JEPA 2.1 video features (or an equivalent released frozen
   encoder after a documented resource test), plus existing YOLO11-Pose,
   ByteTrack and visibility masks. Cache exact frame indices/configuration.
3. Train a small hazard head with three conditional bins and a direct-head
   baseline with matched parameter count.
4. Add the same-recording earlier-versus-recent ranking loss as one isolated
   ablation. Do not assume every attack has visible escalation.
5. Compare RGB-only, pose-only, and RGB+pose. Low-quality poses are retained in
   the eligible denominator; report abstention/coverage rather than deleting
   difficult examples.

### Phase 2: implement camera-local processing without touching C2

For every camera, instantiate one C3 adapter:

```text
camera frame -> C2 detector/tracker -> local track ID, box
             -> C3UpstreamAdapter for that camera -> pose + pair risk
             -> C3 research event with camera_id, local track IDs, timestamp
```

`C3UpstreamAdapter.push_from_c2()` is the intended integration point when C2
only supplies boxes and IDs. Do not run a second independent tracker in C3;
C2's local IDs must pass through unchanged. C3 pair records should retain both
local IDs and a relationship role (`counterpart`) in its own evidence sidecar.

### Phase 3: implement the research-only multi-camera handover service

Add this as a new isolated C3 module, for example
`src/multicamera_handover.py`; it must not edit C2 or the shared event schema.

```text
C2 local tracks from cameras A/B
           |
           v
camera topology + time gate + ReID + quality checks
           |
   accept / defer / reject association
           |
           +--> accepted: new anonymous global track, decayed risk history
           +--> defer/reject: new independent local risk state
```

Recommended internal records:

```text
local_key       = (camera_id, local_track_id, local_segment_id)
global_key      = random UUID, never a person's name
handover_id     = random UUID
association     = accepted | deferred | rejected
association_score, topology_version, time_gap_s, reid_score, quality_flags
risk_origin     = native_current_camera | accepted_decayed_handover
```

Only `accepted` links may initialise a short-lived global risk context. The
current camera must still run its own C3 inference before an operator-visible
warning is emitted. Log every rejected/deferred option so a later audit can
measure wrong-link prevention.

The existing dashboard schema already has `camera_id`, anonymous `track_id`,
`related_tracks` and `evidence`. Put association metadata in a C3 research
sidecar/JSONL initially. Do not overload `track_id` with a real identity or
silently change the shared data contract. A later agreed dashboard enhancement
can display `risk_origin` and handover confidence.

### Phase 4: integrate loitering as a separate fusion policy

C2 emits `suspicious_loitering`; C3 emits `potential_aggression` research
candidate or `fighting` observation. A dashboard/fusion policy may create an
**operator-review priority**, not a new violence class, only when:

- both signals are associated with the same accepted anonymous global track or
  same camera-local track;
- the timestamps lie within a predeclared time window;
- C3 pose/visual quality is adequate and neither signal is suppressed; and
- the resulting record explicitly lists both independent source events.

Use a neutral message: “Loitering and elevated interaction risk were observed;
operator review recommended.” Never write “loitering caused violence” or train
C3 to reproduce C2 decisions. Evaluate C3 alone, C2 alone and this priority
policy separately.

### Phase 5: evaluation and stopping rules

For early aggression, report event Recall in the 1-3-second band, Precision,
F1, PR-AUC, AUROC, false warnings per unique normal camera-hour, lead-time
distribution, compute delay and availability/abstention. A post-onset score is
not an early warning. Bootstrap by source/recording group, not by overlapping
windows.

For handovers, report IDF1/HOTA or the chosen benchmark's MTMC metrics, accepted
link precision/recall, rejected/deferred rate, wrong-link risk propagation,
handover coverage and latency. Risk-continuity metrics must be reported only
where a genuine matched cross-camera ground truth exists.

For fusion, report operator-priority precision/recall, queue volume and false
priorities. It must not replace the primary C3 early-warning endpoint.

Stop and report the limitation if there is insufficient normal camera-hour
coverage for a false-warning claim, insufficient pre-onset history, no
synchronised matched views, or unknown data usage permissions. Do not tune on
the locked test set or on a failed example such as F_9.

## Baselines required for a credible paper

| Area | Required comparison |
|---|---|
| Prediction | Existing pose/ST-GCN, frozen RGB direct head, proposed RGB+pose hazard head without ranking, full proposed method |
| Scene shortcut | static/repeated-context control and earlier-versus-recent same-recording score comparison |
| Occlusion | pose-only versus RGB-only versus RGB+pose, reported by pose quality |
| Handover | camera-local only, always-link, fixed max/mean score fusion, proposed accept/defer/reject policy |
| Loitering | C3 alone, C2 alone, transparent operator-priority rule; no learned hidden fusion first |

## What the final paper can and cannot say

Allowed, if results support it: “On the specified publisher-annotated physical
fight-onset benchmark, the proposed method improved event-level early-warning
recall at the stated false-warning budget.”

Not allowed without new evidence: “The system predicts human intent,” “loitering
causes violence,” “the system identifies a person across cameras,” “the system
predicts first harmful contact,” or “the multi-camera module improves violence
prediction” when only separate tracking data were used.

## Practical order of work

1. Complete and freeze the single-camera onset benchmark. This is the core
   thesis and can start now using existing publisher annotations.
2. Request/obtain allowed NTU/DVD data and audit source overlap before adding it.
3. Implement and validate cross-camera identity handover on a real MTMC source.
4. Add a small consented/synchronised two-camera pilot only if possible; use it
   to demonstrate the system flow, not to claim a large benchmark result.
5. Integrate the transparent C2+C3 operator-priority card last.

This order produces a coherent final-year research project even if a complete
multi-camera violence dataset is unavailable. It also prevents a broad dashboard
integration from being mistaken for validated scientific evidence.
