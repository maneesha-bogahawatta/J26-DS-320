# Component 03 literature map: early physical-fight warning from CCTV

Curated on 19 November 2026. This is a research map, not a claim that it lists
every paper ever published on violence, action anticipation or surveillance.
It prioritises papers and datasets that are directly useful for the proposed
topic: evidence-conditioned, multi-horizon early physical-fight warning from
continuous CCTV. Confirm final citation details through the publisher/library
before submitting a dissertation or paper.

## Reading order: begin here

Read these ten first. They establish what is already known, what this project
can realistically claim, and which data/protocols are appropriate.

| Priority | Paper / resource | Why it is essential for C3 |
|---:|---|---|
| 1 | [Blunsden & Fisher, Pre-Fight Detection, 2009](https://www.scitepress.org/PublishedPapers/2009/17759/pdf/index.html) | Early/pre-fight recognition is an old problem. Do not claim to be the first to predict a fight. It also exposes the ambiguity between pre-fight, normal and actual fighting. |
| 2 | [Perez, Kot & Rocha, Detection of Real-world Fights in Surveillance Videos, ICASSP 2019](https://www.ntu.edu.sg/media/docs/librariesprovider106/publications/video-analytics/detection-of-real-world-fights-in-surveillance-videos.pdf) | Introduces CCTV-Fights with temporal fight boundaries in untrimmed real-world video. It is a key data/protocol reference. |
| 3 | [Cao et al., A New Comprehensive Benchmark for Semi-supervised Video Anomaly Detection and Anticipation, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Cao_A_New_Comprehensive_Benchmark_for_Semi-Supervised_Video_Anomaly_Detection_and_CVPR_2023_paper.html) | Establishes surveillance anomaly anticipation and NWPU Campus. General anticipation is not a new claim. |
| 4 | [Majhi et al., Guess Future Anomalies from Normalcy, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/html/Majhi_Guess_Future_Anomalies_from_Normalcy_Forecasting_Abnormal_Behavior_in_Real-World_WACV_2025_paper.html) | Directly relevant forecasting work. It already uses normal interaction context and uncertainty-aware prediction. |
| 5 | [Wang et al., Streaming Video Crime Anticipation with Spatio-Temporal Causal Reasoning, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Streaming_Video_Crime_Anticipation_with_Spatio-Temporal_Causal_Reasoning_CVPR_2026_paper.html) | State-of-the-art crime-anticipation direction. Its 73K human-verified causal dataset is far beyond this project’s data budget; do not copy its causal claim. |
| 6 | [Penchala et al., Can We Anticipate Violence? Multimodal Learning from Pre-Incident Behavioral Cues, 2026 preprint](https://arxiv.org/abs/2609.40014) | Closest recent physical pre-incident study using face, audio and body motion. Audio + pose fusion alone is not novelty. |
| 7 | [PULS / Latent Clarity, 2026 preprint](https://arxiv.org/abs/2607.03558) | Directly addresses anticipation and scene-prior confounding. It motivates same-recording controls. |
| 8 | [ST-GCN, AAAI 2018](https://arxiv.org/abs/1801.07455) | Baseline skeleton-graph method relevant to the existing C3 implementation. |
| 9 | [Wu et al., Not only Look, but also Listen, ECCV 2020](https://roc-ng.github.io/XD-Violence/) | Key audio-video violence benchmark and weak-supervision reference. |
| 10 | [V-JEPA 2 / 2.1 code and checkpoints](https://github.com/facebookresearch/vjepa2) | Foundation-video representation option. A pretrained encoder is not a violence predictor by itself. |

## A. Direct fight, violence and aggression detection

| Paper | Contribution | Use in this thesis |
|---|---|---|
| [Pre-Fight Detection, 2009](https://www.scitepress.org/PublishedPapers/2009/17759/pdf/index.html) | Classifies fight, pre-fight, post-fight and normal situations from continuous video. | Historical direct baseline; cite when defining why pre-fight labels are difficult. |
| [Hanson et al., Bidirectional Convolutional LSTM for the Detection of Violence in Videos, ECCV Workshops 2018](https://openaccess.thecvf.com/content_ECCVW_2018/papers/11130/Hanson_Bidirectional_Convolutional_LSTM_for_the_Detection_of_Violence_in_Videos_ECCVW_2018_paper.pdf) | Temporal deep-learning violence recognition. | Recognition baseline literature, not a causal online forecasting design because bidirectional processing may use future context. |
| [Perez et al., CCTV-Fights, ICASSP 2019](https://www.ntu.edu.sg/media/docs/librariesprovider106/publications/video-analytics/detection-of-real-world-fights-in-surveillance-videos.pdf) | Real-world untrimmed fight detection and temporal boundaries. | Dataset/method baseline. |
| [Degardin et al., Iterative Weak/Self-supervised Classification Framework for Abnormal Events Detection, 2021](https://www.sciencedirect.com/science/article/abs/pii/S0167865521000507) | Announces UBI-Fights and uses weak/self-supervised abnormal-event learning. | Cite for UBI-Fights provenance; do not call weak labels verified precursor labels. |
| [Detection of Fights in Videos: A Comparison Study of Anomaly Detection and Action Recognition, 2022](https://arxiv.org/abs/2205.11394) | Compares anomaly-detection and action-recognition approaches using UBI-Fights and NTU-CCTV-Fights. | Useful baseline/protocol comparison. |
| [Weakly Supervised Two-Stage Training Scheme for Deep Video Fight Detection Model, 2022](https://arxiv.org/abs/2209.11477) | Weakly supervised fight detection on UBI-Fights. | Compare against weak-supervision assumptions; not a direct early-onset result. |
| [CUE-Net: Violence Detection Video Analytics, CVPR Workshops 2024](https://openaccess.thecvf.com/content/CVPR2024W/ABAW/papers/Senadeera_CUE-Net_Violence_Detection_Video_Analytics_with_Spatial_Cropping_Enhanced_UniformerV2_CVPRW_2024_paper.pdf) | Modern video-violence recognition under difficult surveillance views. | RGB recognition comparison; distinguish it from anticipation. |
| [DVD: A Comprehensive Dataset for Advancing Violence Detection in Real-World Scenarios, 2025](https://arxiv.org/abs/2506.05372) | Frame-level annotated violence database with rich context metadata. | Candidate external transfer data; derived onset anticipation is a new protocol, not its official task. |
| [AI-Based Real-Time Fight Detection Through CCTV Cameras, IPTA 2025](https://ieeexplore.ieee.org/abstract/document/11222032) | Efficient Inception/RNN fight detection. | Practical ongoing-fight comparison; do not use headline accuracy across datasets as a direct comparison. |

## B. Action anticipation and video anomaly anticipation

| Paper | Contribution | Relevance / limitation |
|---|---|---|
| [Temporal Recurrent Networks for Online Action Detection, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Xu_Temporal_Recurrent_Networks_for_Online_Action_Detection_ICCV_2019_paper.html) | Online action detection with immediate-future anticipation. | Supports past-only streaming methodology; not physical fighting. |
| [Anticipative Video Transformer, ICCV 2021](https://arxiv.org/abs/2106.02036) | Learns future-action anticipation from partial video. | Video anticipation is established; compare causal feature use. |
| [Information Elevation Network for Online Action Detection and Anticipation, CVPR Workshops 2022](https://openaccess.thecvf.com/content/CVPR2022W/Precognition/papers/Min_Information_Elevation_Network_for_Online_Action_Detection_and_Anticipation_CVPRW_2022_paper.pdf) | Accumulates past information for online detection/anticipation using RGB features. | Relevant temporal baseline concept. |
| [NWPU Campus benchmark, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Cao_A_New_Comprehensive_Benchmark_for_Semi-Supervised_Video_Anomaly_Detection_and_CVPR_2023_paper.html) | Dataset and model for anomaly detection plus anticipation. | Auxiliary benchmark; restrict physical-fight claims to relevant classes. |
| [AHB-F, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/html/Majhi_Guess_Future_Anomalies_from_Normalcy_Forecasting_Abnormal_Behavior_in_Real-World_WACV_2025_paper.html) | Forecasts abnormal behaviour from normal interaction context. | Closest anomaly-forecasting prior art; official dataset repository still says coming soon. |
| [Uni-DSM, 2026 preprint](https://arxiv.org/abs/2610.11149) | Score-matching framework for video anomaly detection and anticipation. | A modern normal-only alternative; not a replacement for labelled physical-fight onset evaluation. |
| [PULS / Latent Clarity, 2026 preprint](https://arxiv.org/abs/2607.03558) | World-model semantic anticipation and a scene-bias control protocol. | Use its context-only control idea; do not copy its results/claims. |
| [Streaming Video Crime Anticipation with Spatio-Temporal Causal Reasoning, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Streaming_Video_Crime_Anticipation_with_Spatio-Temporal_Causal_Reasoning_CVPR_2026_paper.html) | Crime precursor reasoning with a new heavily curated dataset. | Strongest recent related work; scope is broader crime and its supervision is not available in current C3 data. |
| [Can We Anticipate Violence?, 2026 preprint](https://arxiv.org/abs/2609.40014) | Source-separated pre-incident Normal/Risky clips with face, audio and pose modalities. | Closest multimodal precursor comparator; it is clip classification, not continuous false-warnings/hour evaluation. |

## C. Pose, person interaction and occlusion

| Paper / resource | Contribution | Use in C3 |
|---|---|---|
| [ST-GCN, AAAI 2018](https://arxiv.org/abs/1801.07455) | Spatial-temporal graph convolution for skeleton action recognition. | Existing baseline architecture. |
| [2P-GCN, 2022](https://arxiv.org/abs/2208.06174) | Models intra-person and inter-person relationships for skeleton action recognition. | Direct comparator for pair interaction modelling. |
| [IGFormer, ECCV 2022](https://arxiv.org/abs/2207.12100) | Interactional graph transformer for body-part interaction. | Graph/attention is established; do not claim it as new. |
| [CHI3D, CVPR 2020](https://ci3d.imar.ro/) | Multi-view close interaction data with contact events and accurate 3D pose. | Controlled contact/occlusion stress test; not CCTV violence data. |
| [Hi4D, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Yin_Hi4D_4D_Instance_Segmentation_of_Close_Human_Interaction_CVPR_2023_paper.html) | Multi-view close-human interaction with 2D/3D annotations. | Evaluate pose/contact robustness under overlap; not a natural fight benchmark. |
| [Reconstructing Close Human Interaction with Appearance and Proxemics Reasoning, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_Reconstructing_Close_Human_Interaction_with_Appearance_and_Proxemics_Reasoning_CVPR_2025_paper.html) | Interaction reconstruction with appearance/proxemics reasoning. | Literature for physical proximity/contact limitations. |

## D. Audio-video, uncertainty and reliability

| Paper / resource | Contribution | Use in C3 |
|---|---|---|
| [Not only Look, but also Listen, ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123750324.pdf) | Audio-visual violence detection under weak supervision; XD-Violence. | Audio baseline/data source; weak train labels are not precise early-onset labels. |
| [Anticipative Feature Fusion Transformer, WACV 2023](https://openaccess.thecvf.com/content/WACV2023/papers/Zhong_Anticipative_Feature_Fusion_Transformer_for_Multi-Modal_Action_Anticipation_WACV_2023_paper.pdf) | Anticipatory multimodal feature fusion including audio. | Audio fusion is known; use only as an optional ablation. |
| [Exploiting Completeness and Uncertainty of Pseudo Labels for Weakly Supervised Video Anomaly Detection, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Yu_Exploiting_Completeness_and_Uncertainty_of_Pseudo_Labels_for_Weakly_Supervised_CVPR_2023_paper.html) | Models pseudo-label uncertainty in weak VAD. | Keep weak/provisional labels separate from verified labels. |
| [Training-Free Video Anomaly Detection via Uncertainty-Guided Hierarchical Retrieval, TMM 2026](https://ieeexplore.ieee.org/abstract/document/11685276) | Uncertainty-guided retrieval for VLM video anomaly detection. | Relevant uncertainty baseline; not an early physical-fight benchmark. |
| [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) | Released self-supervised video models, including practical frozen ViT-B/16. | Feature backbone candidate; measure its value against C3 baselines. |

## E. Multi-camera tracking and multi-view action understanding

| Paper / resource | Contribution | Use in C3 |
|---|---|---|
| [WNMF dataset](https://www.ntu.edu.sg/rose/research-focus/datasets) | Fifteen-camera real-world cross-camera tracking and trajectory forecasting. | Evaluate anonymous handover/MTMC tracking only; not violence prediction. |
| [GMT: Effective Global Framework for Multi-Camera Multi-Target Tracking, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhen_GMT_Effective_Global_Framework_for_Multi-Camera_Multi-Target_Tracking_CVPR_2026_paper.pdf) | Global multi-camera trajectory association and a new MTMC dataset. | Establishes that global tracking itself is not novel. |
| [MultiASL: Action Selection Learning for Multi-label Multi-view Action Recognition, 2024](https://arxiv.org/abs/2410.03302) | Selects useful observations from multiple camera views. | Multi-view fusion reference; not anticipation or physical violence. |
| [DTSF: Debiasing Multi-view Action Recognition, Pattern Recognition 2026](https://doi.org/10.1016/j.patcog.2026.113055) | Studies static bias and uneven view information in multi-view recognition. | Strong motivation for quality-aware view fusion/abstention. |
| [CRxK multi-view surveillance crime dataset, Scientific Reports 2025](https://doi.org/10.1038/s41598-025-15058-w) | Re-enacted multi-view crime video resource. | Potential system/demo data after access review; do not call it natural real-world violence. |

## Dataset reading list

| Dataset | Paper / official source | Appropriate role |
|---|---|---|
| UBI-Fights | [Original repository](https://github.com/DegardinBruno/human-self-learning-anomaly) and [dataset provenance paper](https://www.sciencedirect.com/science/article/abs/pii/S0167865521000507) | Main immediate source because local project already uses its temporal annotations. |
| NTU CCTV-Fights | [Official dataset page](https://rose1.ntu.edu.sg/dataset/cctvFights/) and [ICASSP paper](https://www.ntu.edu.sg/media/docs/librariesprovider106/publications/video-analytics/detection-of-real-world-fights-in-surveillance-videos.pdf) | Extra real fight source after academic access approval. |
| DVD | [Official access page](https://sites.google.com/view/dimitrioskollias/databases/dvd) and [paper](https://arxiv.org/abs/2506.05372) | External validation / metadata analysis after supervisor-led access. |
| XD-Violence | [Official project](https://roc-ng.github.io/XD-Violence/) | Optional audio-video experiment; protect official test labels. |
| NWPU Campus | [Official project](https://campusvad.github.io/) | Normal-only anomaly-anticipation auxiliary benchmark. |
| CHI3D / Hi4D | [CHI3D](https://ci3d.imar.ro/) / [Hi4D paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Yin_Hi4D_4D_Instance_Segmentation_of_Close_Human_Interaction_CVPR_2023_paper.html) | Controlled pose/contact/occlusion study only. |
| WNMF | [NTU ROSE dataset page](https://www.ntu.edu.sg/rose/research-focus/datasets) | Camera handover/identity association study only. |

## Recommended literature-review structure

Write the dissertation review in this order:

1. Reactive physical-fight detection in CCTV.
2. Early action/crime/anomaly anticipation from past-only video.
3. Human-pair interaction modelling using pose and RGB evidence.
4. Weak labels, onset-boundary ambiguity and false-alarm evaluation.
5. Uncertainty, abstention and evidence quality in surveillance decision systems.
6. Multi-camera tracking and view/scene bias.
7. The resulting gap: reliable multi-horizon physical-fight warning with
   evidence-quality-aware abstention.

## Papers not to overclaim from

- Do not use a paper’s clip-level accuracy as proof of continuous 1-3 second
  warning performance.
- Do not call UBI, NTU or DVD publisher boundaries human-verified first harmful
  contact labels unless the dataset specifically establishes that definition.
- Do not call an audio-visual detection method an early-prediction method if it
  detects an ongoing event.
- Do not claim multi-camera early-violence performance from WNMF/CHI3D alone:
  they validate different parts of the system.
- Do not cite preprints as peer-reviewed publications; label them as preprints.
