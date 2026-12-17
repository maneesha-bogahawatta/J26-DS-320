# Re-DID CPU study and retrospective ranking audit

The new shrinkage LDA candidate had zero timely first warnings and zero control alarms. Retain V1. No deployment changes or new manual annotations.

| Model | First warning within 1–3 s | Control alarms per hour | Mean within-recording AUC |
|---|---:|---:|---:|
| V1 (archived) | 1/26 | 0 | Not audited |
| Matched Kernel | 2/26 | 131.64 | 0.5495 |
| Hybrid | 1/26 | 0 | 0.5444 |
| MLP | 0/26 | 0 | 0.5090 |
| Shrinkage LDA | 0/26 | 0 | 0.4835 |

Five source-separated CPU fits used the prior protocol. Of the 26 first-contact recordings, 2 had premature first warnings and 24 had none with LDA. The 18 controls provided only 793.05 seconds. Zero alarms in that sample cannot establish a rate below 2.29 per hour.

The additional audit used archived out-of-fold results and no fitting. Within each recording it compares the labelled 1–3 s interval with earlier time, counting ties as half. The mean weights each eligible recording equally. One recording lacked a usable comparison, leaving 25 for all four audited models. The primary recall still counts all 26. These descriptive results near 0.5 provide little evidence of reliable temporal separation. They do not demonstrate a particular cause. Repeated reuse makes this cohort exploratory.

## Research context

- [Re-DID documentation](https://loki.disi.unitn.it/~ReDID/) defines the first-contact boundary. It does not verify intent.
- [Penchala et al.](https://arxiv.org/abs/2609.40014) report pre-incident clip classification on 443 samples. This is a different endpoint.
- [Goswami et al., CVPR Workshops](https://openaccess.thecvf.com/content/CVPR2024W/CLVISION/papers/Goswami_Calibrating_Higher-Order_Statistics_for_Few-Shot_Class-Incremental_Learning_with_Pre-trained_Vision_CVPRW_2024_paper.pdf) motivated testing covariance estimation in a small-sample setting. This was an independent adaptation, not a reproduction.

50 targeted tests passed. Artifacts are in outputs/redid26_cpu_20261217/lda_cv. To repeat the CPU fits from the repository root in PowerShell, use a fresh output folder.

```powershell
Set-Location components/c3_aggression_detection
& ../../outputs/c3_cpu_runtime/python311/python.exe -B -m src.redid26_lda_cv --out "outputs/redid26_cpu_20261217/lda_$(Get-Date -Format yyyyMMdd_HHmmss)"
```
