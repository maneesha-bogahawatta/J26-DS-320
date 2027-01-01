# Component 03 | Real CCTV and first physical contact | 17 December 2026

No new qualifying cohort confirmed. This check requires publicly downloadable real surveillance footage of physical fights and existing verified timestamps for the first physical contact in the same recordings. No new labels were created.

| Source | Evidence and decision |
|---|---|
| [Re-DID, dataset description](https://loki.disi.unitn.it/~ReDID/) | The authors use first contact as the general start rule. They specify 25 vehicle dashcams out of 30 videos, with other devices such as phones for the rest. This is not a verified fixed CCTV cohort. The [existing local audit](C3_CONTACT_EVIDENCE.md) also found no unused full-window sources. |
| [Charlotte Anomaly Dataset](https://github.com/TeCSAR-UNCC/CHAD) | Multiple surveillance views and fighting among the activities. The documented binary anomaly labels do not establish first physical contact. |
| [Multi-Domain Video Moment Retrieval](https://data.mendeley.com/datasets/sn4g76n5xx/1) | The authors describe 50 edited surveillance clips with caption intervals. No first-contact rule confirmed. The file-list request returned HTTP 403, so the archive was not audited. |
| [RoadCrime-CCTV](https://data.mendeley.com/datasets/zck95d5zs7/1) | File-list request returned HTTP 403. No conclusion on the presence of contact annotations. |
| [AI Hub 185](https://aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=115&dataSetSn=185&topMenu=100) | Scenario-based footage and restricted application eligibility. No unrestricted download established. |
| [FightFlow](https://github.com/krishmula/fightflow) | Boxing footage rather than a CCTV cohort of real altercations. |

The access errors apply to this audit only. They do not prove that datasets are unavailable elsewhere. No CPU model was trained. Both requested metrics remain unmeasured for this population. Prior UCF and XD results use event proxies and cannot substitute for a paired first-contact comparison. Existing weights, footage, annotations and the locked UBI split were left unchanged.
