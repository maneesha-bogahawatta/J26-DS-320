# Component 03 research direction review

11 December 2026. Scope remains observable aggression preceding physical fights, with a separate evaluation of warnings 1–3 seconds before first contact. Local CPU and existing modules are the implementation baseline. This is a targeted literature and release review, not an exhaustive systematic review.

## Decision and evidence

The priority is an interaction-centred precursor model with supervised precursor labels, source-separated evaluation and explicit missing-evidence handling. This is a proposed experiment. Its feasibility depends on obtaining existing published precursor annotations. A compatible openly downloadable release was not verified in this review. Research code cannot establish reliable prediction without adequate evaluation data.

The project has already tested ST-GCN, frozen V-JEPA RGB heads, temporal changes, ranking losses and a small causal GRU with future-feature prediction. The GRU classification experiment reached fitting AUROC 1.0000 and development AUROC 0.4774. Adding the future objective yielded 0.4236 development AUROC. These findings support concern about generalization in that pilot. They do not isolate one cause. Repeating this experiment with another architecture would require a new, measurable hypothesis. See [recurrent experiment](CAUSAL_AI_APPROACH_RESULTS.md).

The latest full-recording comparison produced zero timely warnings for both selected policies on four previously cropped fight sources and one previously unscored short-history source. RGB emitted zero alarms and ST-GCN 34 over 0.52 hours of weak no-fight footage. These are small, partly reused research diagnostics. See [full-recording comparison](WHOLE_RECORDING_COMPARISON.md).

## Papers and what they support

| Work | Relevant contribution | Limit for this project |
|---|---|---|
| Blunsden and Fisher, Pre-Fight Detection, VISAPP 2009 | Hierarchical classification of normal, pre-fight, fight and post-fight behavior. Supports studying observable pre-fight stages. | The specific pre-fight annotation release still needs to be obtained. Existing public BEHAVE labels cannot automatically inherit the paper's pre-fight labels. |
| Wu et al., Not only Look, but also Listen, ECCV 2020 | XD-Violence provides long audiovisual recordings and weak violence supervision. | Its ordinary labels do not establish explicit precursor labels or verified contact lead time. |
| Penchala et al., Can We Anticipate Violence?, 2026 preprint | Reports 443 curated pre-incident samples combining facial appearance, audio and pose motion. | Public access to the curated label-to-source mapping was not confirmed. Clip risk classification does not establish continuous warning performance. |
| Yuan et al., Towards Surveillance Video-and-Language Understanding, CVPR 2024 | UCA supplies temporally grounded surveillance descriptions. | Captions may support auxiliary learning. Converting them into precursor decisions creates derived labels requiring distinct provenance. |
| V-JEPA 2 and 2.1, official release | Supplies pretrained video representations and anticipation-related research code. | A pretrained encoder still requires task supervision and evaluation. The project already uses this encoder family. |
| Early Detection of Aggressive Human Behavior in Video Streams Using Deep Spatiotemporal Models, Computers 2026 | Evaluates models under partial observation of video clips. | Observation ratio is a different endpoint from time before contact. Dataset access is stated to be on request. |
| A Cross-Corpus Speech-Based Analysis of Escalating Negative Interactions, 2022 | Studies escalation using TR, SD and NAA corpora, including aggression-level annotations. | Acted interactions and language/domain differences need evaluation. Escalation labels alone do not provide physical-contact timestamps. |

Primary sources, in table order

- [Pre-Fight Detection](https://www.scitepress.org/PublishedPapers/2009/17759/pdf/index.html)
- [XD-Violence paper and release](https://roc-ng.github.io/XD-Violence/)
- [Pre-incident multimodal preprint](https://arxiv.org/html/2609.40014v1)
- [UCA official repository](https://github.com/Xuange923/Surveillance-Video-Understanding)
- [V-JEPA official repository](https://github.com/facebookresearch/vjepa2)
- [Partial-observation study](https://www.mdpi.com/2073-431X/15/5/267)
- [Speech escalation study](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2022.749804/full)

Additional evidence was inspected with limited access. Search-indexed primary material for CMeRT (CVPR 2025) discusses causal online detection and anticipation, and the STCRC supplementary material (CVPR 2026) describes precursor and relation verification. Direct PDF retrieval failed during this review. STCRC remains an access lead, and its physical-fight label schema and release require inspection before use. [CMeRT](https://openaccess.thecvf.com/content/CVPR2025/papers/Pang_Context-Enhanced_Memory-Refined_Transformer_for_Online_Action_Detection_CVPR_2025_paper.pdf), [STCRC supplementary material](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_Streaming_Video_Crime_CVPR_2026_supplemental.pdf)

The public VA30 research repository documents substantial scene/context effects and AI-corrected onset labels. It is useful as an evaluation warning and reproducibility reference. Its own within-fight-video controls weaken the interpretation of its headline early-warning results. This repository is research-code evidence, with peer-review status unverified here. [VA30 repository](https://github.com/nathangamache/violence_anticipation)

## Dataset decisions

| Dataset | Access established by this review | Recommended use |
|---|---|---|
| Curated 443-example XD pre-incident set | Paper accessible, label/source release unverified | First priority for existing explicit precursor supervision. Require source IDs, offsets, labels, splits and academic terms. Contact timing is an additional requirement for the 1–3 s endpoint. |
| STCRC physical-fight subset | Paper lead, release unverified | Second access priority for precursor supervision. Inspect actual annotations and source overlap with UCF/UCA. |
| Re-DID | Official page documents 30 recordings, 73 fight instances, interaction IDs and contact-based boundaries. Media already local. | Contact-timing diagnostics. These recordings have substantial prior evaluation exposure. Multiple interactions within a video remain one source group. Pre-contact time by itself does not label a visible threatening cue. |
| UBI-Fights | Existing locked local data and weak labels | Preserve historical baselines and continuous no-fight evaluation. Ordinary onset labels remain the existing proxy supervision. |
| Original Edinburgh BEHAVE | Official project links public benchmark data | Interaction/benign-action support. The distinct 2022 human-object dataset shares its name. Confirm which label set is obtained. |
| RWF-2000 | Public Zenodo file listing, 9.4 GB | Active-fight representation or detection experiments. Its short clip classes do not resolve precursor supervision. |
| XD-Violence original release | Official media/features links present, individual large media downloads untested here | Audio/video auxiliary experiments once synchronized usable media and source mapping are confirmed. |
| NTU CCTV-Fights | Registration, agreement and approval required | Additional external contact/fight evaluation after checking label definitions. Access timing depends on approval. |
| Xentim synthetic sample | Card accessible, files gated, internal-evaluation terms | Potential synthetic robustness experiment subject to permissions. Academic training/publication rights unverified. Card describes skeleton data without RGB. |

Sources for the additional release checks are [Re-DID](https://loki.disi.unitn.it/~ReDID/), [Edinburgh BEHAVE](https://homepages.inf.ed.ac.uk/rbf/BEHAVE/), [RWF-2000 files](https://zenodo.org/records/15687512), [NTU access](https://rose1.ntu.edu.sg/dataset/cctvFights/) and [Xentim card](https://huggingface.co/datasets/xentim/violence-detection-sample).

## Research question, gap and candidate contribution

**Research question.** Does modelling changes in the interaction between people improve pre-contact warning recall at a fixed false-alarm rate, compared with existing whole-scene RGB and skeleton baselines, under source changes and partial occlusion?

**Defensible gap.** The reviewed work covers pre-fight classification, audiovisual risk recognition and action anticipation. Continuous, source-separated evaluation that ties observable precursors to first physical contact, measures alarms on extended benign footage and controls for scene appearance remains insufficiently demonstrated for this project's setting.

**Candidate contribution.** An interaction-centred temporal model with visibility-aware fusion, evaluated against same-scene benign interaction segments and whole-scene controls. Its contribution would be the measured behavior under these controls, supported by ablations. Merely combining YOLO, tracking, GRU and RGB features does not establish novelty. A first-ever claim is unsupported by this review.

## Concrete model experiment after data access

1. Ingest publisher-provided precursor intervals with original source IDs, reviewer/provenance fields and annotation definitions. Preserve their uncertainty. Split original recordings before extracting windows and link duplicates across datasets.
2. Reuse YOLO11-Pose/ByteTrack and the existing observed/estimated/missing masks. Form candidate pairs from currently visible tracks. Pair selection during inference uses past observations only.
3. Evaluate pair regions covering both people and their interpersonal space. Ground-truth identities from future contact are never used to choose the pair. Such cropping can lose context, so retain whole-scene RGB as a measured ablation.
4. Cache features once. Fit a small causal temporal head over recent pair appearance and normalized relative motion with explicit visibility/availability masks. Compare with the existing whole-scene linear and recurrent heads on identical source groups. Existing scene-reset and gap logic is reusable. Pair feature extraction still has a CPU cost that must be benchmarked.
5. Train precursor classification on actual precursor labels. Add a separate time-to-contact target only where a valid contact reference exists. A published precursor label and a future-event timing target answer different questions.
6. Include benign close interactions and tense situations that do not escalate. A weak no-fight label alone cannot verify that every moment is non-threatening. Report these label definitions explicitly.
7. Treat audio as an optional measured ablation on genuinely synchronized recordings. Reuse the existing audio interfaces. Yelling, cheering and anger need context and do not themselves establish imminent contact. Missing audio must have a visible availability mask.

Pair-centred input is a substantive untested change relative to the documented whole-scene GRU pilot. Success remains a hypothesis. The previous pilot's failure makes data quality, source diversity and controlled ablation essential.

## Validation and completion criteria

Freeze the models and operating thresholds on development data. Report event recall separately at 1, 2 and 3 seconds, plus the existing inclusive 1–3 s window. Report false alarms/hour on full benign recordings, precision/recall for explicit precursor classification, usable coverage, source-bootstrap uncertainty and processing latency. Report early warnings that fall outside the target window.

Use same-video distant pre-contact controls, benign interaction controls, first-frame and elapsed-time controls. Evaluate from frame zero. Keep all frames at or after a warning cutoff out of that prediction's inputs. Include missed/abstained events in event-recall denominators. Evidence of improvement requires repeatable development gains followed by an untouched source evaluation. Repeated Re-DID diagnostics remain diagnostic evidence.

For the paper, report hypothesis, annotation provenance, splits, architecture ablations, full-recording evaluation, negative results and limits. Proposed novelty and publication acceptance remain subject to experimental results and review.

## Deadline-sensitive execution

The immediate dependency is access to existing explicit precursor labels. Existing ready-to-review author requests are [pre-incident dataset request](PREINCIDENT_DATA_REQUEST_DRAFT.md) and [STCRC request](STCRC_ACCESS_REQUEST_DRAFT.md). Sending external messages requires the user's authorization. No author reply or dataset permission is assumed.

Once annotations arrive, first validate their source mapping, cue definitions, contact semantics, licences and split suitability. Then implement the smallest matched pair-region ablation, run development comparisons, freeze the selected model and test once on untouched sources. Dashboard integration follows only for a qualifying trained checkpoint.

If access is unavailable before the deadline, the requested combination of explicit pre-incident supervision, no new manual annotations and verified 1–3-second performance remains blocked. A completed detection/research demonstration and a paper reporting the failed anticipation experiments are feasible deliverables. A scope revision requires the user's and supervisor's decision.

This review added research guidance only. It produced no new trained model or improved performance claim.
