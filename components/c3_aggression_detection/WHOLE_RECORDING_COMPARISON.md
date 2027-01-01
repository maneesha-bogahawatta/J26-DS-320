# Component 03 full-recording warning comparison

9 December 2026 · Local CPU · Recorded-video research evaluation

**The RGB model emitted fewer false alarms, but neither model warned 1–3 seconds before contact on any of the recordings in this comparison.** Seven complete weak no-fight recordings provided 31 min 12 s (0.52 h) of exposure. The existing default checkpoint was retained.

| Frozen policy | Full replays of previously cropped fights | Previously unscored short-history fight | Alarms on seven controls | Observed false alarms/h |
|---|---:|---:|---:|---:|
| Development-selected RGB | 0/4 | 0/1 | 0 | 0.00 |
| Current ST-GCN | 0/4 | 0/1 | 34 | 65.38 |

| Complete no-fight recordings | Duration | RGB alarms | ST-GCN alarms |
|---|---:|---:|---:|
| First three controls | 6 min 40 s | 0 | 3 |
| Three additional controls | 11 min 44 s | 0 | 7 |
| Long continuous control, n_620_1_0_1_0 | 12 min 48 s | 0 | 24 |

The single long control contributed 24 of the 34 ST-GCN alarms. The rate is therefore sensitive to the choice of footage. With zero RGB alarms in only 0.52 hours, the deployment false-alarm rate remains uncertain.

## Why the models missed the target window

RGB produced a usable score at all 20 target-window decisions across the four primary fights. Every raw value was below the frozen threshold. The closest was 0.759135 on `pos_008_small`. ST-GCN returned a score at 15/20 decisions. It abstained throughout that window on `pos_008_small`. RGB also emitted four warnings elsewhere in the four fight recordings and ST-GCN emitted three. On the short-history source, RGB scored two of five target-window decisions (0.280 and 0.261), and ST-GCN abstained at all five. Each model also emitted one warning outside the target window on that source. Median successful lead time is undefined for both.

The earlier two-recording pilot reported 2/2 RGB hits on recordings already known to have produced hits in a prior experiment. The counts above exclude that pilot. Four previously cropped fights and one previously unscored short-history example do not establish early-warning generalization. An independent recall estimate still requires additional source-disjoint complete recordings with published contact timing and adequate pre-contact history.

## Does the RGB score rise as contact approaches?

We compared the same frozen RGB timeline on each of the four primary fight recordings across two adjacent, equal-duration intervals before first contact. The table gives median and maximum usable raw scores. The earlier interval uses lead times over 3 through 5 seconds, and the target interval uses over 1 through 3 seconds. Each cell summarizes five scored decisions, except the earlier interval of pos_030_small, which contains four. The official emitted-warning metric above is unchanged.

| Re-DID source | Median, 3–5 s before | Median, 1–3 s before | Maximum, 3–5 s before | Maximum, 1–3 s before |
|---|---:|---:|---:|---:|
| pos_008_small | 0.502 | 0.717 | 0.790 | 0.759 |
| pos_022_small | 0.538 | 0.647 | 0.763 | 0.683 |
| pos_025_small | 0.741 | 0.421 | 0.805 | 0.481 |
| pos_030_small | 0.213 | 0.251 | 0.378 | 0.327 |

The median rose in three recordings. The maximum occurred in the earlier of these two intervals in all four. This descriptive check shows why a peak alone is a poor timing rule on these cases. It cannot establish what the people were doing at the peak or select a new threshold. A precursor-supervised experiment requires published labels identifying the observable cue, and independent recordings with a contact time to measure the warning horizon.

## Evaluation question

When the two frozen policies start at frame zero, how often does each emit a warning 1–3 seconds before the first published physical contact? How often does it emit a warning during complete UBI recordings labelled no-fight?

## Models and measurement

The RGB model is the development-selected mean-ranking readout on frozen V-JEPA 2.1 ViT-B/16 features at 128 px. Its threshold is 0.7600. The comparison model is the guarded default ST-GCN onset head at 0.603839. The 76 tensors in the embedded baseline matched the default checkpoint exactly. Neither model was fitted or retuned for these recordings. UBI evaluation media came exclusively from the validation split.

Both policies processed the same recordings from the start to EOF, with decisions every 0.4 seconds of video, the existing smoothing and confirmation policy, and the existing tracking resets. Published contact frames were used only to score the resulting timelines. A recording counts as a hit if at least one emitted warning falls from one through three seconds before contact. An abstention during this window still counts toward the recall denominator. False alarms per hour use the total duration of weakly labelled UBI no-fight recordings, including time when a model abstained. Other warnings on a fight recording are reported separately because the rest of that recording has no verified benign label. Lead times are video timestamps in offline replay. Operator delivery latency was not measured.

## Source selection

- **Primary fight replay.** Four Re-DID recordings outside the first two-recording full replay were selected by stable source-ID hash order. Their earlier contact-centred excerpts had already been evaluated. The full streams and alarm histories were new for these four sources.
- **Previously unscored fight.** The original benchmark excluded four Re-DID sources for short prehistory. Of these, only `pos_011_small` permits any warning with at least one second of lead. Publisher contact frame 83 at 29 fps yields 2.862 seconds. The observable target interval is 0–1.862 seconds after recording starts. Contact in the other three recordings occurs before one second. The short-history result is reported separately.
- **Controls.** Under stable source-ID ordering, the first batch selected three unused UBI validation groups with durations of 96–320 seconds. A second batch excluded those groups and selected three recordings of 180–320 seconds. A third batch selected one continuous recording of 600–900 seconds. Selection excluded groups in the prior fitting, development and diagnostic manifests and control rosters inspected by the runner. Each batch recorded the actual IDs, durations and checkpoint hashes before inference. These are publisher weak no-fight labels.

## Reproduce on PowerShell

Results and per-decision CSVs are in [four-fight replay](outputs/whole_recording_expanded_v1/results.json), [short-history replay](outputs/whole_recording_coldstart_v1/results.json) and [continuous no-fight replay](outputs/whole_recording_long_control_v1/results.json). Independent recounts from the CSVs matched all reported hits, warning counts and durations. Source groups were disjoint across the three runs. Six contact, frozen-comparison and temporal-ranking tests passed. Processing RGB in bounded chunks produced exactly the same 68 embedding vectors as the earlier extractor on 68 real windows spanning a chunk boundary.

Run from the project root. Each run requires a new output directory and uses the existing local media, locked manifest and checkpoints.

```powershell
Set-Location 'C:\Users\Kulanjana\Downloads\J26-DS-320\components\c3_aggression_detection'
$python = (Resolve-Path '..\..\.venv\Scripts\python.exe').Path
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
& $python -B -m src.whole_recording_pilot --expanded --out "outputs/replay_expanded_$tag"
& $python -B -m src.whole_recording_pilot --cold-start --out "outputs/replay_coldstart_$tag"
& $python -B -m src.whole_recording_pilot --long-control --out "outputs/replay_long_control_$tag"
$env:PYTHONPATH = (Resolve-Path 'data/phase1_work/testdeps').Path
& $python -B -m pytest -q -p no:cacheprovider --basetemp "outputs/replay_tests_$tag" tests/test_first_contact.py tests/test_frozen_cpu_comparison.py tests/test_temporal_pairwise.py
```
