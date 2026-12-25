# Component 03 public data screen · 13 December 2026

Eligibility requires downloadable inputs, published explicit pre-incident annotations and matched first physical contact timing. No new training or independent evaluation was possible from the releases checked.

* [UCA](https://github.com/Xuange923/Surveillance-Video-Understanding) provides captions separately from UCF-Crime footage. The local training JSON has 37 Fighting sources and 419 captions. All intervals were within duration. 19 captions from 12 sources mentioned arguments, quarrels or confrontations. These are text matches only. The fields duration, sentences and timestamps do not establish verified precursor/contact pairs.
* [VA30](https://github.com/nathangamache/violence_anticipation/blob/main/DATA.md) publishes metadata without bundled footage or features. The benchmark targets 10–30 seconds.
* [NWPU Campus](https://arxiv.org/pdf/2305.13611) defines anticipation from upcoming anomalies. Such derived targets fall outside the explicit cue requirement.
* [FS-UCF-Crime](https://zenodo.org/records/21336651) listed a placeholder only at screening.

## CPU recheck of archived results

Use redid_split_first_v1 only. The older two runs reused validation controls for development. Six previously studied Re-DID recordings and 1,200 seconds of weak UBI controls are exploratory. Only the first warning counts.

| Archived run | First warning 1–3 s | Control alarms | Observed per hour |
|---|---:|---:|---:|
| ST-GCN | 0/6 | 28 | 84 |
| RGB | 0/6 | 0 | 0 |
| RGB change | 0/6 | 7 | 21 |

RGB had four premature and two late first warnings. Three recordings had a later warning in range. Zero observed control alarms gives a one-sided 95% Poisson upper bound of 8.99/hour. No model was promoted.

From components/c3_aggression_detection in PowerShell, use a fresh output path for each replay audit.

~~~powershell
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.audit_uca_release
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.audit_first_alarm --out "outputs/recheck_$([guid]::NewGuid()).json"
~~~
