# Component 03 | Dataset decision for first-contact anticipation

**Use the existing Re-DID visual features for an exploratory comparison with earlier moments from each recording. Keep paired movement optional.** Use UBI-Fights for training auxiliaries and normal footage. Reserve genuinely new, independently timed CCTV for a future confirmation study. No reviewed source satisfies all requirements for that final study.

## What the local CPU audit found

The [published contact protocol](https://loki.disi.unitn.it/~ReDID/) defines a fight boundary by first contact. Of 30 downloaded recordings, four had less than four seconds of prehistory under the [existing eligibility rule](FIRST_CONTACT_FULL_RESULTS.md). The remaining 26 are development recordings because previous experiments examined them repeatedly. Published timing does not establish agreement by two independent reviewers.

The [audit script](src/phase4_coverage.py) checks stored SHA-256 values against the cache manifests, source digest consistency, model IDs and the contact times against the local [publisher conversion](outputs/first_contact_annotations_v2/redid_publisher_sources.csv). It uses the existing [pair tracker](src/dyad_features.py). The [per-recording CSV](PHASE_4_COVERAGE.csv) records availability, with no model predictions.

| Requirement at a sampled time 1–3 seconds before contact | Available out of 26 |
|---|---:|
| At least one eligible pair | 11 (42.3%) |
| Pair continuously eligible for at least 1.2 seconds up to that time | 7 (26.9%) |
| Pair continuously eligible for at least 2 seconds | 4 (15.4%) |
| Two non-overlapping 1.2-second histories of the same tracked pair, the first ending earlier than the warning band | 3 (11.5%) |
| Two such histories using cached RGB features, by timestamp availability alone | 25 (96.2%) |

The 1.2-second screen is an exploratory feasibility choice. Durations in target_s and earlier_s measure the longest uninterrupted history ending in each period and can extend before the period. A zero can indicate a single observation. shared_id_s measures the shorter of the two best histories for a common ID pair, maximised across pairs. Only separated checks non-overlap. Track IDs can switch and a visible pair may be bystanders. The RGB check resets at gaps over 0.65 seconds. It cannot exclude edits, guarantee comparable movement or establish calm behaviour. These counts omit delivery delay and cannot measure recall.

Only 001, 007 and 030 passed the separated pair screen. Recording 020 lacked sufficient RGB history. Keep all 26 in the evaluation denominator. Select comparable non-overlapping earlier periods for training only. Evaluate the frozen model continuously without supplying contact times or choosing a window at inference.

## Dataset comparison

Access describes publisher listings or existing local copies. A listed link does not guarantee a working download. Where a video licence was unclear, treat reuse as unresolved and check permission before distributing footage or features.

| Collection and access | Size, labels and lead-in | Bias and recommended use | Licence evidence |
|---|---|---|---|
| [Re-DID](https://loki.disi.unitn.it/~ReDID/) · reduced files local | 30 fight videos, 26 eligible. Published first-contact frames. | 25 dashcams, remaining devices include phones. Best local timing evidence, limited fixed-camera transfer. | Publisher download, no explicit redistribution grant confirmed. |
| [UBI-Fights](https://socia-lab.di.ubi.pt/EventDetection/) · local split | 1,000 videos, 80 h total, 216 fight and 784 normal. Frame-level fight intervals, variable lead-in. | Treat starts as proxies. Different settings may reveal the class. Use separate normal recordings for alarm rates. | Authors request citation. Broader video licence unclear. |
| [RWF-2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection) | 2,000 short surveillance clips, 300,000 frames. Binary fight labels. No guaranteed pre-contact period. | Clip selection favours visible action. Low priority for anticipation. | Authors withhold videos for privacy. Modification, redistribution and commercial use restricted. |
| [XD-Violence](https://roc-ng.github.io/XD-Violence/) · multiple hosts, one training link disabled | 4,754 untrimmed videos, 217 h, audio, weak training labels and temporal test annotations. Lead-in varies. | Mixed productions, music and multiple anomaly types. Use training sources for auxiliary work only. | No general reuse licence verified. |
| [UCF-Crime](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) · publisher link, [local subset](UCF_SHORT_TRANSFER_RESULTS.md) | 1,900 untrimmed videos, 13 anomaly categories plus normal footage. Training labels are weak. Pre-event footage possible. | Category and caption starts can precede or follow contact. Use as a separate transfer check. | Check author access conditions. Mirror availability does not resolve rights. |
| [RLVS](https://www.kaggle.com/datasets/karandeep98/real-life-violence-and-nonviolence-data) · [dataset description](https://www.mdpi.com/2073-431X/15/5/267) | 2,000 clips, 1,000 per class. Clip labels only. Reliable prehistory unknown. | YouTube source and trim bias. Optional recognition benchmark. | Direct Kaggle access and underlying video licence unconfirmed. |
| [Bus Violence](https://doi.org/10.5281/zenodo.7044203) · local archive | 1,400 clips, 700 per class. [Measured](BUS_VIOLENCE_RESULTS_20261218.md) 0.53–1.60 seconds at playback rate. | Staged transport events. Too short for full lead-in. Eight automatic proposals remain provisional. | CC BY-NC 4.0. |
| [CUHK Avenue](https://www.cse.cuhk.edu.hk/~leojia/projects/detectabnormal/dataset.html) · local controls | 16 training, 21 test videos. [613.12 seconds](AVENUE_CONTROL_RESULTS.md) of training footage used. No fight-contact target. | Single location with outliers. Report as a separate short control screen. | Publisher download, broader reuse terms unconfirmed. |
| [VA30, 2026 update](https://github.com/nathangamache/violence_anticipation) · benchmark files | Development results cover 3,515 videos and 344 eligible fights with at least 30 seconds of prehistory. Source videos separate. | 10/30-second evaluation and mixed camera types. Useful methodology, potential overlap with existing sources. | MIT code. [Data rules](https://github.com/nathangamache/violence_anticipation/blob/master/DATA.md) separate. |
| [Xentim](https://xentim.com/datasets/violence-detection/) · local [sample card](data/xentim_public_20261217/README.md) only | 12,396 synthetic sequences in full release. Sample describes 288 sequences from 24 events with phase and contact labels. Verify lead-in per event. | Twelve views per event. Group views together. Simulation cannot independently verify real-world recall. | Sample gated for internal evaluation only. Vendor says version 1.1 no longer sold. |
| [Penchala et al., 2026](https://arxiv.org/abs/2609.40014) · paper | 443 pre-incident samples derived from XD-Violence, variable context, normal/risky labels. | Closely related task, shared sources and no continuous contact endpoint established by the abstract. | Separate downloadable release and reuse terms unconfirmed. |

## Decision for the next phase

1. Reuse frozen RGB embeddings for within-recording comparisons. Test against elapsed time, earlier placebo boundaries and the existing Motion Guard and V1 policies. Keep all windows from a source together. Treat earlier moments as comparison windows, never confirmed peaceful examples.
2. The local UBI manifest contains 791 training, 141 validation and 68 locked test videos. Keep the test split sealed. Use disjoint training and calibration sources. The [2.741-hour UBI control set](LONG_CONTROL_RESULTS_20261226.md) and Avenue have already been examined. Report their results by source as exploratory. Avoid pooling duplicate or overlapping footage across collections.
3. For independent confirmation require new fixed-camera footage, an explicit contact definition, timing provenance and long no-fight recordings. Keep weak and AI labels separate. Track missed warnings by crowding, lighting and visibility. No face identification. Human review is required for each alert.

## Reproduce from components/c3_aggression_detection

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
$rows = & $py -B -m src.phase4_coverage
if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
$rows | ConvertFrom-Csv | Format-Table
```
