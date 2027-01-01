# Component 03 · Provisional CPU trial · 13 December 2026

Offline research only. Cached features from 92 UBI training videos yielded 455 scored pre-onset windows. AI proposals constrained by weak timing retained 9 positive and 106 negative windows from 44 videos. 340 windows stayed unlabelled. No manual reviews or verified cue labels were added. The combined fit used 79 positive and 769 negative windows. The original checkpoint and annotations remain unchanged.

| Replay | First warning 1–3 s | Premature / late / silent | Weak control alarms in 20 min | Observed alarms/h |
|---|---:|---:|---:|---:|
| ST-GCN cached reference | 0/6 | 1 / 0 / 5 | 28 | 84 |
| Previous RGB | 0/6 | 4 / 2 / 0 | 0 | 0 |
| Provisional RGB | 1/6 | 4 / 1 / 0 | 0 | 0 |

The timely first warning on pos_020_small preceded the published contact by 2.034 s. Two other recordings had timely repeats only. Both RGB runs had 3/6 with any timely alarm. The six Re-DID recordings were previously inspected. These timings use the recording clock and exclude processing latency. The one-sided 95% Poisson upper bound for zero control alarms is 8.99/h. This small comparison cannot establish generalization.

Verified replay identity, disjoint provisional source IDs and equal control durations. Three existing pilot test functions passed by direct invocation because pytest was unavailable in the CPU runtime. No locked test media used.

From the component folder in PowerShell

~~~powershell
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.provisional_cpu_trial --out "outputs/provisional_$([guid]::NewGuid())"
~~~

Original run files are under outputs/provisional_cpu_trial_v1. Preserve provisional.json separately from reviewed annotations.
