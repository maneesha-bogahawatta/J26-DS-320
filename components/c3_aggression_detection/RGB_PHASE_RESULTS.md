# Can RGB evidence recover warnings lost to sampling?

**Decision.** Keep the existing research player. The additional trigger frequently fired too early. Cross-checking the two schedules removed a motion-based hit without removing any control alarms.

## Where the shifted warnings went

Re-DID 025 had no upstream proposal after the 200 ms sampling shift. A change to the final contrast cutoff cannot restore that warning. In 010 the first shifted proposal arrived 0.8 s before the published boundary, too late for the target. In 021 the original timely warning came from motion alone. Only 005 and 023 remained timely under both schedules. The missing 025 warning motivated a separate RGB trigger upstream of the proposal filter.

## CPU experiment

Used existing CLIP appearance and scene-relative movement scores from the source-held models. Nine shifted RGB logs ended at the first upstream alert. Replayed those nine recordings from the beginning to the last decision before contact and verified earlier scores and timestamps within 0.00001. Reused the 17 complete positive traces and the 68 control traces. Rebuilt original scores from cached embeddings. No manual labels, new model weights, locked test tuning or dashboard edits.

For each fold, scale positive appearance change above 0.5 and positive motion margin by their root mean squares across eight development controls, weighting recordings equally. Take the smaller scaled value. Use the maximum development score as a strict cutoff, calibrated separately for one observation and the minimum across two consecutive observations. The latter resets on a gap over 600 ms or neutral evidence. The combined policy adds that second trigger to Motion Guard with a five-second cooldown.

| Policy | Original timely | Shifted timely | Timely on both | Original / shifted premature | Control alarms/h original / shifted |
|---|---:|---:|---:|---:|---:|
| Motion Guard | 5/26 | 2/26 | 2/26 | 3 / 3 | 0.75 / 1.49 |
| Single RGB observation | 1/26 | 0/26 | 0/26 | 13 / 14 | 14.20 / 14.20 |
| Two RGB observations | 1/26 | 0/26 | 0/26 | 14 / 13 | 7.47 / 13.45 |
| Guard plus two observations | 4/26 | 1/26 | 1/26 | 14 / 13 | 8.22 / 14.20 |

## Dual-schedule replay

This follow-up uses previously computed warning streams from both schedules. A proposal needs supporting RGB scores on the other schedule within 250 ms. A later confirmation emits at the confirmation time. Positive support uses the existing appearance above 0.5 and motion margin above zero. High support uses the one-observation development cutoff.

| Policy | Timely first warnings | Premature | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|
| Earliest of either schedule | 5/26 | 5 | 3 | 2.24 |
| Positive support | 4/26 | 5 | 3 | 2.24 |
| High support | 1/26 | 1 | 1 | 0.75 |

Positive support discarded 021. High support retained only 025 as timely. This is an exploratory replay. The two schedules reuse the same video. They do not establish performance on arbitrary offsets or independent cameras. The supporting check has no joint scene-cut ID in these logs, so confirmation across a camera cut cannot be excluded. It must not be enabled in production.

All comparisons use the first warning 1–3 s before the published boundary in 26 development fights and one assigned model per control across 4,817.05 unique seconds. The weak controls include a previously flagged decoder issue in n_379, retained in all rates. Fixed simulated delivery delays are in the CSVs. End-to-end dual-stream latency remains unknown. No claim of verified intention or generalisation follows from these replays.

## Reproduction

From Component 03 with the existing cache and CPU runtime, 37 focused tests passed.

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m src.rgb_phase_tail
& $py -B -m src.rgb_phase_reference
& $py -B -m src.rgb_phase_trial
& $py -B -m src.rgb_cross_support
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_rgb_phase_trial.py','tests/test_contrast_player.py','tests/test_normal_contrast.py','tests/test_phase_player.py','tests/test_phase_controls.py','tests/test_phase_check.py','tests/test_shifted_recurrence.py']))"
```

[Per-clock results](outputs/rgb_phase_tail_v1/trial/summary.csv) · [Cross-clock results](outputs/rgb_phase_tail_v1/trial/support/summary.csv) · [Per-recording events](outputs/rgb_phase_tail_v1/trial/support/events.json)
