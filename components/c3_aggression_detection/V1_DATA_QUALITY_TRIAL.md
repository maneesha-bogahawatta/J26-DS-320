# V1 data quality study · 13 December 2026

No gain in first-warning recall. Keep V1 unchanged. Both CPU retrains used the same architecture, training procedure, development split and original provisional labels. No manual reviews or locked test footage were used.

## Data

34 local UBI training fight files were outside the original V1 input catalog. Fourteen had insufficient history and one lacked an interval. Of 266 proposed windows across 19 recordings, 264 had complete inputs. No new recordings were downloaded. The new annotations are provisional and refer to weak publisher timing. Neither AI agreement nor the pair selection establishes ground truth.

The proposed research comparison pairs samples from the same recording and permits abstention. This tests whether matched examples can reduce the imbalance of new labels. It is an experimental contribution with no claim of scientific priority. The models providing proposals share training history. Their agreement is not independent verification.

| Run | New positive / negative | Contributing new videos | First warning 1–3 s | Any warning in range | Weak control alarms |
|---|---:|---:|---:|---:|---:|
| V1 | 0 / 0 | 0 | 1/6 | 3/6 | 0 |
| V1 with ordinary additions | 2 / 165 | 19 | 1/6 | 3/6 | 0 |
| V1 with paired additions | 1 / 1 | 1 | 1/6 | 4/6 | 0 |

Each row uses the original development selection procedure. All three had four premature first warnings and one late first warning. Control exposure was 2,016 seconds per model, comprising 1,200 original and 816 additional seconds. The one-sided 95% Poisson upper bound is 5.35 alarms/hour. Neither additional short-history nor weak-onset recording yielded a timely first warning.

An additional check fixed the V1 operating point across the original six recordings and 1,200 control seconds. First hits remained 1/6 and control alarms remained zero for all three. Any-hit counts were 3, 4 and 3 respectively. The extra repeat in the paired run is not a consistent gain. Only one new pair survived. The evaluation recordings were reused, so this is exploratory. Label correctness and generalization remain unmeasured.

Five data selection tests passed. For a clean reproduction in a separate checkout with the original caches, run from the component folder. Existing experiment directories are protected from overwriting.

~~~powershell
$python = '..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.paired_data_cpu prepare
& $python -B -m src.paired_data_cpu plain
& $python -B -m src.paired_data_cpu paired
& $python -B -m src.paired_data_cpu fixed
& $python -B -m unittest discover -s tests -p test_paired_data_cpu.py
~~~
