# Component 03 research results · 8 December 2026

Component 03 now runs two independent research signals on recorded video. The
early signal estimates a UBI-Fights published onset 1–3 seconds ahead. The active
signal scores whether a fight is already happening. The prototype produces a
skeleton-overlay MP4, timestamped scores and research notifications. The local
experiment provides a reproducible demo and a measured comparison. Reliable
pre-contact aggression prediction and live CCTV response remain unverified.

## Implementation and evaluation

- The pipeline reuses YOLO11n-Pose, ByteTrack, causal pose preprocessing and the
  existing ST-GCN features. The compact pretrained MC3-18 encoder contributes
  eight RGB frames at 8 fps with the last frame at the decision time. No input
  after that time or before a scene reset enters its RGB clip.
- The active-fight readout uses RGB plus pose features, a pose availability
  indicator and group/class weighting. It fitted 351 positive and 570 negative
  windows using the original UBI binary fight intervals. Training omits the
  0.1-second band around interval edges. The active score can fall back to RGB
  when pose quality is insufficient. Its research threshold is 0.94.
- The train-internal development split selected a pose-only early policy at
  threshold 0.86 from five choices. Its development result was 3/18 timely
  warnings and 5 off-target notifications, compared with 2/18 and 8 for the
  original early head. The earlier RGB + pose pilot remains available at its
  previously frozen 0.79 threshold for research comparison and demo.
- All thresholds and readouts were fixed before the three validation replays.
  The first two cohorts contain 29 sources from previous analyses. Nine
  additional source groups were selected using label availability, clip length
  and stable seeded ordering. The third cohort has one fight and eight
  no-fight contexts. The locked test supplied zero training or tuning examples.

| Method | Target-band warnings or active detections | Off-target notifications | Notifications on no-fight clips |
|---|---:|---:|---:|
| Original ST-GCN early head | 1/14 fights | 10 | 6 |
| Previous RGB + pose early pilot | 2/14 fights | 3 | 1 |
| Development-selected pose early policy | 0/14 fights | 3 | 2 |
| Original ST-GCN active head under replay policy | 0/14 events | 8 | 4 |
| New RGB + pose active readout | 1/14 events | 1 | 1 |

These are issued events across 38 short contexts (760 decision opportunities).
Off-target counts include no-fight alerts and alerts outside the applicable
target interval in fight clips. The original active head is replayed with its
stored threshold and the same causal notification policy for comparison.

The active head's AUROC on paired usable windows rose from **0.476 to 0.638**
on the historical cohort (193 windows, 42 positives), while average precision
fell from **0.318 to 0.308**. On the second cohort (149 windows, 9 positives),
AUROC fell from **0.647 to 0.556** and average precision from **0.297 to 0.069**.
The third cohort had just one paired positive window. Its ranking is too
unstable to use as evidence of improvement. Frame-window ranking, single-window
threshold metrics and sustained event notifications measure different outcomes.

The same-recording onset diagnostic compares scores from 1–3 seconds before
the publisher's first fight frame with earlier scores from that recording. Equal
scores count as half a win. The RGB + pose early pilot scored **0.408**,
**0.347** and **0.400** across the three cohorts, with all 14 fights scored.
The development-selected early policy scored **0.713** on 7 of 8 historical
fights and **0.462** on 4 of 5 in the second cohort. It lacked paired timing
evidence on the extra fight. The pilot produced two timely warnings, but its
scores did not consistently rank the pre-onset window above earlier footage.

## Demonstrations

| Recorded validation source | Research output | Published timestamp | CPU run including render |
|---|---|---|---:|
| `f_3_1_0_0_0` | RGB + pose pilot early warning at 68.2 s | Onset at 70.266667 s, 2.07 s after warning | 34.56 s for 8 s |
| `f_207_0_0_0_0` | New active-fight alert at 11.2 s | Onset at 10.6 s, 0.60 s before alert | 43.86 s for 8 s |

Both MP4s passed a full FFmpeg decode. Their event timestamps are source video
times. Reported runtimes include pose and RGB inference, export and rendering
under concurrent local CPU jobs. The clips illustrate the output format and
recorded examples. They provide no measurement of live alert lead time.

- [Early warning video](outputs/fight_system_v1/demo_early/demo.mp4) and [event JSON](outputs/fight_system_v1/demo_early/notifications.json)
- [Active-fight video](outputs/fight_system_v1/demo_active/demo.mp4) and [event JSON](outputs/fight_system_v1/demo_active/notifications.json)
- [Training report](outputs/fight_system_v1/fit.json), [historical comparison](outputs/fight_system_v1/audited_historical/comparison.json), [second comparison](outputs/fight_system_v1/audited_previous_additional/comparison.json) and [extra validation comparison](outputs/fight_system_v1/audited_extra_validation/comparison.json)

## Newer encoders, audio and validation readiness

- V-JEPA 2.1 ViT-B/16 is a candidate frozen video representation for a GPU
  experiment with the same causal cutoffs, ROIs and pose head. This computer's
  PyTorch install is CPU-only. No V-JEPA results were measured. The compact MC3
  branch remains the implemented comparator. [Meta paper](https://arxiv.org/abs/2603.14482) · [Official model release](https://github.com/facebookresearch/vjepa2)
- Published pre-incident risk classification already combines image, body and
  audio cues. The defensible Component 03 question is whether temporal evidence
  improves *within-recording*, continuously timed warnings at a matched
  false-alarm budget. A useful control is the current within-recording ranking
  plus position-only and static-image baselines. [2026 pre-incident study](https://arxiv.org/abs/2609.40014) · [VA30 benchmark and shortcut analysis](https://github.com/nathangamache/violence_anticipation)
- Local XD-Violence has **800** test videos and **500** temporal annotation rows.
  The audit found **59** single-class fighting clips and **299** normal clips
  with an audio stream and enough duration for the candidate comparison. The
  clips have 48 fight and 199 normal source groups, of which 22 and 117 have
  online-video identifiers. An online identifier cannot establish CCTV origin.
  Audio content, cross-dataset duplicates, editing and first-contact timing
  still need validation. The local XD test files are reserved for frozen
  external evaluation. Audio added value was not measured. [Local inventory](outputs/fight_system_v1/xd_audio_audit/summary.json) · [XD-Violence publisher](https://roc-ng.github.io/XD-Violence/) · [Published human evidence reference](https://arxiv.org/abs/2611.26776)
- Existing UBI records contain no eligible strict contact/precursor events and
  no reviewed negative camera-hour exposure. To validate 1–3 seconds before
  first contact without collecting new annotations, use an independent source
  with already verified first-contact times, complete prehistory and sustained
  negative footage. The published clip and incident labels audited above are
  useful for weaker endpoints. [Strict evaluation output](outputs/early_warning_audit_2026_12_08/verified_evaluation.json)
- NTU CCTV-Fights is an additional fight-detection benchmark. Its annotation
  instructions intentionally include extra seconds at event edges, so its
  published starts cannot establish exact contact lead time either.
  [NTU dataset paper](https://www.ntu.edu.sg/media/docs/librariesprovider106/publications/video-analytics/detection-of-real-world-fights-in-surveillance-videos.pdf)

## PowerShell reproduction

Run from the project root. `--label` identifies a new output directory. The
commands below use the existing frozen checkpoint, with unique replay and
demo paths. Running `fit` requires a new `--out` path to preserve the prior fit.

```powershell
Set-Location C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection
$python = '..\..\.venv\Scripts\python.exe'
$runSuffix = Get-Date -Format yyyyMMdd_HHmmss
$ubi = Import-Csv data/foundation/v1/ubi_locked.csv

& $python -B -m src.fight_system compare --label "replay_hist_$runSuffix"
& $python -B -m src.fight_system compare --label "replay_second_$runSuffix" --val-index outputs/early_onset_ubi_v1/fresh_validation/val_index.json
& $python -B -m src.fight_system compare --label "replay_extra_$runSuffix" --val-index outputs/fight_system_v1/extra_cohort/val_index.json

$earlyClip = ($ubi | Where-Object { $_.split -eq 'val' -and $_.video_id -eq 'f_3_1_0_0_0' }).video
& $python -B -m src.fight_system predict --label "demo_early_$runSuffix" --early-policy previous_rgb_pose --video $earlyClip --start 63.766667 --seconds 8
$activeClip = ($ubi | Where-Object { $_.split -eq 'val' -and $_.video_id -eq 'f_207_0_0_0_0' }).video
& $python -B -m src.fight_system predict --label "demo_active_$runSuffix" --video $activeClip --start 5.6 --seconds 8
& $python -B -m src.xd_audio_readiness --output "outputs/fight_system_v1/xd_audio_audit_$runSuffix"
```

To recreate the additional cohort in a fresh directory:

```powershell
& $python -B -m src.early_onset_cohort --exclude-index outputs/early_onset_ubi_v1/fresh_validation/val_index.json --minimum-prehistory 4.25 --per-class 8 --out-dir "outputs/fight_system_v1/extra_cohort_$runSuffix"
```

To refit from the same train/development split and run the Component 03 suite:

```powershell
& $python -B -m src.fight_system fit --out "outputs/fight_system_refit_$runSuffix"
Set-Location ..\..
$c3Project = Join-Path (Get-Location) 'components/c3_aggression_detection'
$env:PYTHONPATH = @((Join-Path $c3Project 'data/phase1_work/testdeps'), (Join-Path $c3Project 'data/dashboard_deps_v1'), $c3Project, (Join-Path $c3Project 'legacy'), (Join-Path (Get-Location) 'dashboard/backend')) -join ';'
& .\.venv\Scripts\python.exe -B -m pytest components/c3_aggression_detection/tests components/c3_aggression_detection/tests_optional dashboard/backend/test_c3_integration.py -q -p no:cacheprovider
```

The opt-in run leaves the guarded default checkpoint and shared dashboard in
place. The existing recordings, pose caches, annotations and teammates' files
were preserved. Cleanup moved 43 generated Python and test cache files into a
recoverable archive. [Restore manifest](outputs/cache_cleanup_20261208_170809/restore_manifest.json)

The Component 03, optional and shared-backend integration suite passed
**312 tests and 65 subtests**. Starlette emitted one dependency deprecation
warning. `git diff --check` passed. The worktree changes are uncommitted.
