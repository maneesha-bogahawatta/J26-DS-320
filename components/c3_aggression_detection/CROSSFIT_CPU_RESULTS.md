# Component 03 · Expanded CPU evaluation · 13 December 2026

**Decision: retain V1 as the reference.** The new candidate produced two timely first warnings against UBI publisher segment starts, with twelve additional false alarms on the same controls. First physical contact prediction remains unverified.

## Provisional annotation inventory

The local OpenCV build lacked its ML module. The clip study reused all cached samples with a separate PyTorch CPU classifier. No decode failures remained. These scores describe sampled clips, can include post-event material and must never be used as timing ground truth or as input to the warning experiment.

| Dataset | Files scored | Clip check only | Agreement with weak file class |
|---|---:|---|---:|
| RWF-2000 | 1,989 | 400 validation clips | 275/400 |
| Real Life Violence Dataset | 2,000 | File-group cross-validation | 1,545/2,000 |
| UBI-Fights | 932 | 141 validation recordings | 134/141 |

The 4,921 entries are local file counts. File groups and sparse samples cannot exclude every near duplicate. RLVS lacks reliable original recording groups. None of these figures measures early warning. The 68 locked UBI recordings were excluded. The 800 local XD-Violence videos were previously matched to the official test partition and were left unused. The 131 standalone WAV files lack linked first-contact timestamps. No new manual reviews.

## Separate timing study

The preceding RWF trial had no accepted positive timing examples. RWF has no reliable contact clock here. This trial used 111 UBI training sources with cached data, including 19 additional sources outside the V1 input catalog. Five source-separated folds supplied out-of-fold predictions. Of 513 eligible weak windows, 145 provisional positives came from 55 recordings, 128 were provisional negatives and 240 remained unresolved. Agreement was 273/513 (53.2%), close to the 270/513 majority fraction. An increase in label count does not establish better ground truth.

The CPU refit used 215 positive and 791 negative samples in total including retained original data. Training and development sources were excluded from paired evaluation. The previous six Re-DID fight replays were not run. Earlier experiments had examined some validation sources, so the comparison is exploratory.

| Dataset | Endpoint | V1 first hits | Refit first hits | Control time | V1 / refit alarms |
|---|---|---:|---:|---:|---:|
| UBI | Weak first segment start | 0/15 | 2/15 | 3,144 s | 2 / 14 |
| CAVIAR | Cropped fighting-state windows | 0/4 | 1/4 | 16 s | 0 / 1 |
| BEHAVE | Cropped activity windows from one session | 0/6 | 0/6 | 64 s | 0 / 1 |
| RWF | 12 negative controls | — | — | 60 s | 0 / 2 |
| Re-DID dancing | Two control recordings | — | — | 179.93 s | 0 / 1 |

All 15 UBI validation fights with at least three seconds before the first marked segment were evaluated from time zero through onset or later. The 60 distinct UBI controls include full recordings and excerpts. The 52 min 24 s exposure yielded 2.29 vs 16.03 alarms/hour. With the V1 operating point held fixed, the refit also had 2/15 first hits but 28 alarms (32.06/hour). No threshold was selected on those results.

The two nominal UBI leads were 1.067 s and 2.80 s. Only one stays in range for every timestamp shift within ±0.1 s. No verified first-contact comparison with the earlier Re-DID 16.67% is possible. Do not pool cropped and full-history results or extrapolate short control samples to operational reliability.

## Verification

Nine unit tests passed across test_crossfit_cpu.py and test_new_source_cpu.py. The read-only verifier recounted first hits and alarms, checked paired source lists, confirmed exclusion of the earlier six and checked the clip catalog against locked UBI groups. Run in the component folder in PowerShell.

~~~powershell
$py = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $py -B -m src.verify_crossfit_results
& $py -B -m unittest discover -s tests -p test_crossfit_cpu.py
& $py -B -m unittest discover -s tests -p test_new_source_cpu.py
~~~

Artifacts: outputs/clip_catalog_cpu_v1/annotations.json, outputs/crossfit_cpu_v1/provisional.json, fit.json, experimental_head.pt and comparison.json. The partial_check file omits the last five positive recordings and is superseded by comparison.json.
