# Component 03 | Technology for warnings before a physical fight

The target is the first operator-visible warning 1–3 seconds before first physical contact. A system that recognises a punch after it starts can score well on violence detection and still miss this target. This scan uses abstracts and publisher summaries. Full-paper assessment is pending.

## What the current evidence supports

In the [local region experiment](REGION_WITNESS_RESULTS.md), Motion Guard gave 5 timely first warnings in 26 recordings and averaged 1.79 control alarms/hour. Comparing the proposed area with another patch in the same frame yielded 6/26 and 3.14/hour. Premature warnings rose from three to five. This is one extra timely warning on previously studied videos. Keep Motion Guard as the reference.

On [14 additional recordings](UCF_SHORT_TRANSFER_RESULTS.md) all three tested systems stayed silent before the annotated event. The event descriptions include activities such as arrival at a counter. These timestamps cannot establish first physical contact. Report this separately from the 26-recording study.

## Technology shortlist

| Approach | Evidence from the scan | Implication for Component 03 |
|---|---|---|
| Pre-incident learning | [Penchala et al., preprint](https://arxiv.org/abs/2609.40014) use 443 source-separated samples from XD-Violence with variable lengths of pre-incident context. | Learn from footage ending before the incident. A binary clip score leaves the first warning time unknown. |
| Pose and tracking | [Ganesh, preprint](https://arxiv.org/abs/2608.27879) compares body pose with simple person geometry under a shared pipeline and highlights scene shortcuts. | Compare relative movement and distance against pose features. Check whether background alone predicts the label. Retain missing-joint flags. |
| Video transformers | [Swin–Temporal Transformer](https://www.nature.com/articles/s41598-026-81683-8) uses a motion filter to select local groups for video analysis. | Cropping can save compute. Check how many pre-contact cues a hard motion filter would discard. |
| Video foundation models | [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) learns dense visual features from images and video. | Consider frozen features offline. Measure CPU cost before deciding whether it can run on camera streams. |
| Vision-language models and lightweight streaming | [BUSTER, BMVC 2026](https://www.bmva.org/bmvc/2026/proceedings/papers/paper_01051.html) transfers a larger model's knowledge to a smaller anomaly detector with adaptive sampling. | A small model can learn from a larger offline model. Test whether sampling misses short interactions. An unusual event alone is insufficient evidence of a fight. |
| Audio and video | [Audio-visual fusion and normality retrieval](https://www.sciencedirect.com/science/article/pii/S1077314226003449) compares inputs with a memory of normal training examples. | Try visually similar benign interactions first. Only consider permitted, synchronised audio available before the decision. Exclude impact sounds after contact. |

## Decision for the next review

Prioritise work that can distinguish escalation from ordinary close interaction in the same setting. Ask whether two people approaching each other provide more information than the background, camera type or crowd density. Look for evidence on hugging, play, boarding and queueing. These are proposed checks, with no claim of novelty or gain.

Assume local CPU, recorded CCTV and no new manual training labels. Use only past and current frames at each decision. Keep machine-estimated boundaries provisional. Count delivered warnings including processing delay, report premature warnings separately and measure false alarms on long no-fight recordings. Check error rates by camera, lighting, crowding and visibility. Use temporary track IDs, avoid face recognition, minimise stored footage and require human review of every alert.
