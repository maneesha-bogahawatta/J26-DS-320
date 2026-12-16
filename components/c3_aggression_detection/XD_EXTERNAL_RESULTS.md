# Component 03 | Fresh external CPU comparison | 17 December 2026

**Decision** Keep the default unchanged. None exceeded 13.33% first-warning recall while staying below 2.29 false alarms per hour.

The [XD-Violence](https://roc-ng.github.io/XD-Violence/) test videos were already stored locally and previously inventoried. This evaluation used 139 distinct online source IDs, taking the alphabetically first eligible clip per source. There were 22 single-class fight clips and 117 normal clips with 26,116.21 seconds (7.2545 hours) of normal footage. Fight recordings ran from the start up to the first published segment onset. These timestamps are proxies. Physical contact and CCTV provenance were not independently verified. No manual annotations were added.

Two new classifiers were fit on 535 existing UBI training recordings with selection on 195 development recordings. No prior UBI comparison replay. The subspace ensemble had 0/26 timely development events and no false alarms. Nearest neighbour had 3/26 and 1.33 alarms/hour. Both were frozen before XD scoring. The existing Reservoir checkpoint served as the matched reference. V1 was not run here. Prior UBI rates are not paired comparisons on this population.

| Model | Timely first warnings | Recall | False alarms | Alarms/hour | Controls with alarms |
|---|---:|---:|---:|---:|---:|
| Reservoir | 2/22 | 9.09% | 784 | 108.07 | 88/117 |
| New subspace neural ensemble | 0/22 | 0% | 14 | 1.93 | 8/117 |
| New nearest neighbour | 0/22 | 0% | 2,085 | 287.41 | 109/117 |

The neural ensemble was silent on all 22 positives. For nearest neighbour, 14 first warnings were too early, one too late and seven absent. The large difference from development shows that previous performance did not transfer reliably. The source populations and recording durations differ, so the cause is unresolved. Avoid reusing this cohort for tuning and then claiming fresh validation.

25 tests passed. Separate recounts matched all summaries. No exact duplicate sampled sequences within XD or across XD and UBI fit/development were found. Re-encoded or partially overlapping recordings cannot be ruled out. The locked UBI videos were excluded and no production settings changed.

[Recount](outputs/xd_external_20261217/audit.json) · [Comparison](outputs/xd_external_20261217/comparison.json) · [Development](outputs/xd_external_20261217/frozen/protocol.json) · [Neighbour study](outputs/xd_external_20261217/frozen/neighbor.json)

To verify the saved results from the project root in PowerShell

```powershell
Set-Location .\components\c3_aggression_detection
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.xd_comparison_audit
```
