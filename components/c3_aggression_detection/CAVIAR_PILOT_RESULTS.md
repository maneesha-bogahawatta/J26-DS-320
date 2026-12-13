# CAVIAR published pre-fight-state pilot — 12 December 2026

## Evidence and scope

The [official CAVIAR release](https://groups.inf.ed.ac.uk/vision/DATASETS/CAVIAR/CAVIARDATA1/) supplied four acted fight videos and two visually similar meeting videos with their XML files. Original media and XML are preserved in `data/caviar_pilot_v1/raw/`; `data/caviar_pilot_v1/audit.json` records SHA-256 hashes, frame counts, label spans, model provenance and results. No UBI-Fights locked test item was used. The baseline checkpoint remained unchanged.

The XML explicitly marks a group with role `fighters` and situation `joining`, followed by situation `fighting`. These are publisher-assigned **activity states**. `fighters` during joining is a retrospective role annotation; it must not be supplied as an online feature. The transition to `fighting` is **not documented as first physical contact**. The XML contains no separate threatening-cue onset.

| Fight scene | Joining frames | Joining duration at 25 FPS | First fighting frame | Usable scores in 1–3 s before fighting / decisions | Research alerts in that interval |
|---|---:|---:|---:|---:|---:|
| Fight_Chase | 284–296 | 0.52 s | 297 | 0 / 10 | 0 |
| Fight_RunAway1 | 240–318 | 3.16 s | 319 | 2 / 10 | 0 |
| Fight_RunAway2 | 233–276 | 1.76 s | 277 | 1 / 10 | 0 |
| Fight_OneManDown | 192–233 | 1.68 s | 234 | 5 / 10 | 0 |

The official MPEG files decode at 25 FPS. Their frame counts are 5–7 frames longer than their XML frame lists, with XML numbered from zero. This audit uses XML frame numbers as original video frame indices; any precise event-timing claim still needs visual alignment of the boundary frames. The pilot scored an eight-second range around each fight-state boundary using `src.predict_advanced` with the existing default checkpoint and research-alert option. Across four fight scenes, **17/160** sampled decisions had usable pose scores; the 1–3 s intervals had **8/40** usable decisions. **0/4** scenes produced a 1–3 s research alert before the annotated fighting state. This is an activity-state pilot result, not verified contact-warning recall.

| Meeting control | Scored range | Usable scores / decisions | Research alerts |
|---|---:|---:|---:|
| Meet_WalkTogether1 | 9–17 s | 11 / 40 | 1, at 11.0 s |
| Meet_WalkTogether2 | 5–13 s | 2 / 40 | 0 |

The two meeting controls total only 16 seconds, and most decisions abstained. One false alert in this tiny sample cannot give a reliable false-alarms-per-hour estimate. It does show that benign joining can trigger the current model. For comparison, the four fight clips had zero research alerts even when explicitly enabled. Default operational alerts remain disabled.

## Decision

The public CAVIAR `fighters/joining` labels provide a small, explicit pre-fight **state** pilot without new manual annotation. They do not satisfy the strict 1–3-second first-contact endpoint or provide enough independent incidents to fit and validate a publishable model. The immediate technical bottleneck on these low-resolution clips is pose coverage, before model threshold selection. Preserve these six scenarios as a separate auxiliary diagnostic; do not merge them into verified contact ground truth. Adding the current model's scores or inferred labels to the publisher XML would create circular supervision.

## Reproduce

From `components/c3_aggression_detection` in PowerShell, with the repo's embedded CPU Python:

```powershell
$py = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $py -m src.predict_advanced --video data/caviar_pilot_v1/raw/Fight_RunAway1.mpg `
  --start 6 --seconds 8 --out-dir outputs/caviar_pilot_recheck_fra1 --research-alerts
```

Outputs for the other five scenes are in `outputs/caviar_pilot_v1_*`. `tests/test_behave_transfer.py` remains green: 3 passed in 5.41 s. No CAVIAR-specific model training or checkpoint change was made.

## Generic pose recovery follow-up

The existing tracking experiment had selected detector confidence **0.10** and image size **960** on UBI development data. `src.caviar_pose_recovery_pilot` reused those settings on the same six CAVIAR source clips and eight-second ranges, with the same YOLO11n-Pose weights, ByteTrack, causal preprocessing, baseline ST-GCN checkpoint, decision policy and research-alert opt-in. This is a detector-setting transfer check, not CAVIAR-specific tuning. Source hashes and checkpoint hash were checked before extraction. Separate caches and full score timelines are in `outputs/caviar_pose_recovery_v1/`; originals are preserved.

| Scene | Usable decisions, 0.25/640 → 0.10/960 | Usable decisions 1–3 s before fighting | Research alerts 1–3 s before fighting |
|---|---:|---:|---:|
| Fight_Chase | 0/40 → 0/40 | 0/10 → 0/10 | 0 → 0 |
| Fight_RunAway1 | 6/40 → 15/40 | 2/10 → 6/10 | 0 → **1** at 10.2 s, 2.56 s before fighting state |
| Fight_RunAway2 | 1/40 → 0/40 | 1/10 → 0/10 | 0 → 0 |
| Fight_OneManDown | 10/40 → 23/40 | 5/10 → 9/10 | 0 → 0 |
| Meet_WalkTogether1 | 11/40 → 24/40 | — | one benign research alert in both settings |
| Meet_WalkTogether2 | 2/40 → 11/40 | — | zero in both settings |

Fight-scene coverage rose from **17/160 to 38/160** decisions; target-window coverage rose from **8/40 to 15/40**. The recovery is uneven: Fight_Chase remains entirely abstained and Fight_RunAway2 loses its one usable decision. The model now gives a research warning before the published *fighting activity state* in **1/4** scenes, while still warning on a meeting control. The alert comes from one visible tracked person and a weak-onset ST-GCN score; it is not proof of interaction understanding or 1–3-second warning before first physical contact. The median published bounding box around both joining fighters is only 62×31 pixels in Fight_Chase and 99×49 pixels in Fight_RunAway1 within 384×288 video; small subjects are a plausible source of pose loss. Six acted scenes and 16 seconds of controls cannot establish a reliable recall or false-alarm rate. Earlier UBI full-recording work with the same settings also found no timely ST-GCN warnings in four primary fight recordings; therefore these settings are **not promoted as the dashboard default**.

Reproduce the separate transfer check with a fresh output directory:

```powershell
$py = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $py -m src.caviar_pose_recovery_pilot --out outputs/caviar_pose_recovery_recheck
```

The follow-up completed all six scenes without fitting, threshold selection, or locked-test access. Re-reading `comparison.json` verified its manifest hash, all six source entries, 38 usable fight decisions and one target-window research alert. The existing tracking recovery tests passed **2/2** after setting `YOLO_CONFIG_DIR` to a workspace output directory; the first collection attempt failed because Ultralytics tried to read a sandbox-blocked user settings directory. The existing BEHAVE transfer tests passed 3/3. No new checkpoint or dashboard change was made.

A subsequent frozen [pose-model and target-pair screen](CAVIAR_PAIR_TRACKING_SCREEN.md) found that YOLO11s-Pose raised usable pose coverage but did not improve reliable tracking of both future fighters. The ST-GCN feature contract correctly blocked incompatible model scoring. Neither pose candidate was promoted.
