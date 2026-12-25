# Component 03 | Can the first alarm arrive 1–3 seconds before physical contact?

13 December 2026 · Exploratory CPU replay

## Research question and proposed contribution

How much does counting any alarm instead of the first alarm overstate warning success in complete recordings? Compare the two measures for each recording, including silent recordings. Report the number of apparent successes attributable only to later alarms. Pair these results with time spent observing ordinary activity and challenging social interactions. This is a proposed evaluation contribution. Scientific priority remains unestablished.

## Correction to the earlier report

The two earlier Re-DID RGB pilots drew 16 fitting controls and six development controls from the UBI validation partition. Those results cannot support an independent UBI validation claim. The corrected experiment used 23 fitting and seven development controls from the original UBI training partition. No locked test media were used. The Re-DID sources had previously been examined. The exploratory split used 16 fight recordings for fitting, four for development and six for full replay. Two dancing recordings were used for fitting and two previously examined ones for comparison.

The earlier pilot also selected by any timely alarm. The revised pilot ranks development results by timely first alarms. The corrected RGB run had 2/4 timely first alarms on cropped development examples and 0/6 on the separate full recordings. Different sources and recording lengths prevent a causal interpretation of that difference.

| Saved replay | Any timely alarm | Timely first alarm | Earlier than 3 s | Less than 1 s or after contact | Silent | Alarms in 20 min of UBI controls |
|---|---:|---:|---:|---:|---:|---:|
| ST-GCN reference | 0/6 | 0/6 | 1 | 0 | 5 | 28 |
| Corrected RGB | 3/6 | 0/6 | 4 | 2 | 0 | 0 |
| RGB change comparison | 2/6 | 0/6 | 5 | 1 | 0 | 7 |

The RGB result drops by 50 percentage points under first-alarm scoring. Its zero UBI alarms in 20 minutes give a one-sided 95% upper bound of 8.99 alarms/hour under a constant Poisson rate assumption. Real alarms can cluster. No operational reliability claim follows. The two reserved dancing recordings had zero RGB alarms in about three minutes. The ST-GCN reference uses the pilot replay settings and does not measure live dashboard latency.

## Evidence and dataset choice

- [Rota et al.](https://loki.disi.unitn.it/~ReDID/ICIP_CameraReady.pdf) and the [Re-DID release](https://loki.disi.unitn.it/~ReDID/) provide the closest available timing reference. The original interaction start uses first contact. This does not establish a visible threatening cue or independently verified harmful contact in each recording.
- [Pre-Fight Detection](https://www.inf.ed.ac.uk/publications/online/1382.pdf) already studied pre-fight classification. The local BEHAVE release lacks the paper's separate pre-fight labels. CAVIAR joining and fighting states cannot establish contact times.
- [Penchala et al.](https://arxiv.org/abs/2609.40014) and [Wang et al.](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wang_Streaming_Video_Crime_CVPR_2026_supplemental.pdf) are leads for explicit precursor evidence. A public downloadable physical-fight subset with corresponding cue intervals and first-contact times remains unconfirmed.
- [VA30](https://github.com/nathangamache/violence_anticipation) highlights the importance of same-recording comparisons. Its published horizons differ from this study. [URBANITE](https://github.com/Vicomtech/Urbanite) describes synthetic scenes and distinguishes Hit from Fight. Its Hit milestone cannot automatically be applied to Fight.

For a future independent evaluation, reserve complete unseen recordings with explicit cue and contact labels. Group views, excerpts and duplicate uploads of one incident together. Report missing history separately, retain missed events, and predefine how separate incidents within one long recording are scored. Include ordinary and energetic social footage with documented review coverage. No new cue annotations were created here.

## Reproduce from the component directory

The audit reads the three saved experiment reports. Use a fresh output name.

```powershell
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.audit_first_alarm --out outputs/first_alarm_recheck.json
```

The corrected report is in outputs/redid_split_first_v1/results.json. The cross-run audit is in outputs/first_alarm_audit_v2.json. The response forecast, RGB pilot and pair annotation suites passed 22 tests.
