# V1 on a different video cohort · 13 December 2026

No measured gain. The original six Re-DID recordings were excluded from evaluation. No locked test media were used. The videos were already stored locally. Some UBI sources have appeared in earlier project work, so this is not an independent final test.

## Data and training

24 distinct RWF-2000 training sources (16 fight, 8 non-fight) were screened separately from UBI validation. Group, file hash and sparse visual checks reduce duplicate risk without guaranteeing no overlap. Of 240 scored windows, 77 from eight sources received provisional negative labels and 163 remained unresolved. No positive additions qualified. Another 72 windows lacked complete inputs. RWF clip categories do not provide first-contact times. The two AI label sources share training history.

V1 was refitted on the CPU with 79 original positive and 846 total negative samples. Original files and default weights remain unchanged. No new human annotations were created.

## Paired evaluation

The first 20 seconds of each of nine UBI validation recordings contained a weak publisher onset. Five separate complete UBI no-fight recordings provided 112 seconds of controls. All results use these same recordings.

| Run | First warning 1–3 s before weak onset | Silent positive recordings | Control alarms |
|---|---:|---:|---:|
| Original V1 | 0/9 | 9 | 1/112 s |
| Retrained V1 | 0/9 | 9 | 1/112 s |
| Retrained with original operating point | 0/9 | 9 | 1/112 s |

All runs produced one control alarm on the same recording. The extrapolated 32.14 per hour is highly uncertain given only 112 seconds. Each fight prefix had 47 scored windows. No first-contact recall estimate is available on this cohort. The earlier 1/6 figure used different recordings and contact references. Do not interpret the difference as a decline or an improvement.

Six automated tests passed. Artifacts are under outputs/new_source_cpu_v1 including roster.json, comparison.json and retrained/provisional.json. No model was promoted.
