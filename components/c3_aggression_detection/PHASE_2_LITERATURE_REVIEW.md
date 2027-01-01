# Component 03 | Can a camera warn before a physical fight?

## What would count as evidence?

Let C be the independently verified time of first aggressive physical contact and A the time an operator receives the first warning. A timely warning has 1 ≤ C − A ≤ 3 seconds. Count an earlier first warning separately even if the system repeats it inside the target window. Include missed events and failed tracks in the denominator. Measure false alarm episodes per hour of independently defined non-fight footage. Report processing delay separately if only video timestamps are available.

**None of the results reviewed below establishes that complete claim.** The closest work answers parts of the question. Distinguish the ability to recognise risky clips, forecast a future event category and deliver a timely first alarm.

## Reading scope

This targeted review covers eight papers and one research repository. Searches included pre-incident violence, CCTV crime anticipation, interaction representations, anomaly forecasting, streaming inference and the methods shortlisted in [Phase 1](PHASE_1_TECHNOLOGY_SCAN.md). Each heading links to the source. Abstract-only entries rely on the authors' stated results. Partial readings include selected methods or results sections. No paper is claimed as read in full. Results are author-reported and were not independently reproduced.

## A. Evidence about events before onset

### 1. [Penchala et al. | Can We Anticipate Violence?](https://arxiv.org/abs/2609.40014) · 2026 preprint · Abstract only

The authors separated 443 XD-Violence samples by source and excluded the incident from each variable-length input. They compared small transformers using tracked body motion, audio and facial-region appearance. Their best DeiT-Tiny combination reached 91.21% accuracy, 88.96% balanced accuracy, 93.65% F1 and 96.38% ROC-AUC on the held-out normal-versus-risky task.

**Limit.** The evaluation starts with selected clips. It leaves open how often a continuously running camera warns too soon or misses an event. The reported figures include a facial stream. C3 should omit facial analysis and avoid transferring those numbers to a body-only system.

### 2. [Majhi et al. | Guess Future Anomalies from Normalcy](https://openaccess.thecvf.com/content/WACV2025/papers/Majhi_Guess_Future_Anomalies_from_Normalcy_Forecasting_Abnormal_Behavior_in_Real-World_WACV_2025_paper.pdf) · WACV 2025 · Selected paper and supplement sections

SIaT encodes interactions during normal activity to forecast abnormal behaviour. AHB-F draws on UCF-Crime, LAD-2000, UCF-CrimeV2, UBI and CCTV-Fight. The [supplement, Figure 2](https://openaccess.thecvf.com/content/WACV2025/supplemental/Majhi_Guess_Future_Anomalies_WACV_2025_supplemental.pdf) reports the best average mean average precision (mAP) among the compared methods for human-to-human anomalies over predictions spanning seconds 1–8. I could not verify a fight-only numerical score from that figure.

**Limit.** The group includes several event types. A forecast of a future anomalous category does not establish the time of the first punch. Check for reused footage before treating this collection as external evidence.

### 3. [Ganesh | What Do Interaction Representations Actually Measure?](https://arxiv.org/abs/2608.27879) · 2026 preprint · Abstract only

With tracking, training and evaluation held fixed, the study compared box geometry, joint representations and frozen visual features. The UCF-Crime subset contained 15 anomalous videos and the XD-Violence subset contained 137. Pose did not beat simple geometry in the small comparison. After controlling sequence length, pre-onset frames retained 39–91% of the original video-level AUC separation above chance. This range measures retained separation, not accuracy.

**Limit.** Title cards and watermarks can reveal the source. The small sample cannot exclude a modest benefit from pose. Comparisons using the same camera and background matter when interpreting any apparent pre-contact signal.

### 4. [Gamache | VA30](https://github.com/nathangamache/violence_anticipation) · 2026 technical benchmark · Repository README and results tables, separate from the papers

Linear classifiers use frozen SigLIP 2 image–text prompt scores. A warning requires two high scores within three seconds. Eligible fights have at least 30 seconds of preceding calm video. On the external evaluation, 145 eligible CCTV-Fights events were compared with 29.6 hours of MEVA footage. The imminent model warned at least 10 seconds ahead for 28.3% of eligible fights and recorded zero alarms on MEVA. Its AUROC was 0.984 against MEVA and 0.481 against calm moments from the same fight videos.

**Limit.** A separate camera collection made the task look much easier. Zero observed alarms over limited footage does not guarantee a zero underlying rate. A warning 20 seconds early can count as a success here and as premature for C3. The benchmark is a capstone project with its own onset conventions.

## B. What detection results can tell us

### 5. [Early Detection of Aggressive Human Behavior in Video Streams Using Deep Spatiotemporal Models](https://www.mdpi.com/2073-431X/15/5/267) · 2026 · Selected methods, results and tables

RAMT-BinaryHeatNet combines colour, residual motion and temporal features. The Real Life Violence and Non-Violence dataset has 1,000 clips per class. At 60% of the clip, F1 reached 0.9527 and balanced accuracy 0.9533. Full-clip F1 was 0.9342 and ROC-AUC was 0.9871.

**Limit.** Sixty percent of a clip can already include a fight. For example, a contact at second 2 of a 10-second clip would be visible for four seconds by that cutoff. This example illustrates the timing problem and is not a measured sample.

### 6. [Kinematic gating and a local Swin–Temporal Transformer](https://www.nature.com/articles/s41598-026-81683-8) · Scientific Reports 2026 · Abstract only

A motion filter and SVM select nearby groups for 16-frame visual classification. Across 5,716 clips from five public collections and staged PTIT campus footage, F1 was 91.4% ± 0.3% in domain, 80.8% averaged across held-out datasets and 71.5% on unseen PTIT cameras.

**Limit.** Camera transfer is costly even for recognition. A motion filter can also discard quiet interactions before escalation. The timing of discarded events matters for C3.

### 7. [Hu et al. | Audio-visual fusion and normality knowledge retrieval](https://www.sciencedirect.com/science/article/abs/pii/S1077314226003449) · CVIU 2026 · Abstract and publisher highlights

The model retrieves examples from a memory built from negative training videos and combines the distance from normal behaviour with an audio-visual score. XD-Violence frame-level average precision increased from 84.29% to 85.71%, a 1.42 percentage-point gain.

**Limit.** Localising violent frames can benefit from impact sounds. Restrict any audio to permitted, synchronised samples available by the decision time. Evaluate silent footage separately.

## C. Tools that could support a CPU system

### 8. [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) · 2026 preprint · Abstract only

Hierarchical self-supervised training produces dense visual features. The authors report 7.71 mAP for short-term object interactions on Ego4D and 40.8 Recall@5 for action anticipation on EPIC-KITCHENS.

**Limit.** Both tasks use first-person footage. Neither score estimates fight recall. A frozen encoder still costs compute, and its input must stop at the decision frame.

### 9. [Ahn et al. | BUSTER](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01051.html) · BMVC 2026 · Abstract only

A vision-language teacher assigns provisional anomaly rankings to train a smaller streaming model. On UCF-Crime and ShanghaiTech, the authors report comparable performance to dense sampling while processing 53.2% of frames, with reported throughput of 496.7 frames/s.

**Limit.** These are the authors' runtime conditions. Local end-to-end CPU latency remains unknown. A teacher's ranking cannot verify physical contact, and adaptive sampling can miss a brief cue.

## Interpretation for the supervisor

The strongest warning about evaluation comes from VA30 and Ganesh. A model may recognise which recording is likely to contain a fight while failing to identify when it will begin. Preserve both comparisons below.

| Comparison | Question answered |
|---|---|
| Pre-contact versus earlier calm periods from the same recording, matched for visible people where possible | Can the model locate escalation while the setting stays similar? |
| Continuous unseen no-fight footage with queues, play, greetings and crowded movement | How often would an operator have to inspect an unnecessary alert? |

The [C3 development study](REGION_WITNESS_RESULTS.md) gained one timely warning in 26 recordings while mean control alarms rose from 1.79 to 3.14 per hour. The [14 additional clips](UCF_SHORT_TRANSFER_RESULTS.md) use activity-start labels with uncertain contact timing. Keep those results separate. Neither result establishes live operator delivery.

Use anonymous short-lived tracks and retain only necessary evidence. Report missed warnings and false alerts by camera, visibility, crowding and lighting. Never infer intent from appearance. Every alert requires human review. No model, dataset or deployment change follows from this review alone.
