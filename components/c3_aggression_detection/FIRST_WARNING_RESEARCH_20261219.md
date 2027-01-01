# When does an early warning count? A timing study of physical-fight anticipation

**Component 03 | 19 December 2026 | Offline research draft**

## Research question and contribution

Does learning the time of the first warning from published event boundaries improve 1–3 second warning recall at a low false-alarm rate? A clip can contain a correctly classified fight even when the first warning is too early or too late. A second warning can also hide a bad first warning. This study measures those errors separately.

The proposed contribution is a controlled comparison of a first-response interval loss and window classification on frozen video features, including sensitivity to timing uncertainty, domain shift and a silent model. It uses existing event supervision without new human annotation. It is not annotation-free or a claim of priority.

Prior work covers [optimal timing of interventions, NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/c26a8494fe31695db965ae8b7244b7c1-Abstract-Conference.html), [anomaly anticipation, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Cao_A_New_Comprehensive_Benchmark_for_Semi-Supervised_Video_Anomaly_Detection_and_CVPR_2023_paper.pdf) and [future semantic learning, Neurocomputing 2026](https://www.sciencedirect.com/science/article/abs/pii/S0925231226015481). The implementations here are independent adaptations.

## Method

Reused frozen V-JEPA 2.1 features. The main test used 26 [Re-DID](https://loki.disi.unitn.it/~ReDID/) recordings with at least three seconds before the publisher's first-contact boundary. Only frames before that boundary were evaluated. Reused five source-separated folds of 6, 5, 5, 5 and 5. Each fold had four development fights and one development dancing control. The first alarm alone counted. The 18 main controls (two dancing and 16 Avenue) contributed 793.05 seconds once each. Nine separate UBI validation negatives added 1,904 seconds. No locked UBI test data were used.

The transfer models also trained on 20 [UT-Interaction](https://cvrc.ece.utexas.edu/SDHA2010/Human_Interaction.html) action-start proxies and 12 RWF non-fight clips. UT is training data in this experiment. Its activity starts are not physical-contact labels. The expanded variant added 23 UBI training negatives for fitting and seven for development. V1 uses its own original training recipe, so the matched window model is the loss ablation.

For each training recording, the interval objective scores the probability of no response before the desired interval times the probability of at least one response inside it. Negative recordings contribute survival over their observed span. This surrogate differs from the final replay policy. All thresholds were selected on development data. V1 was replayed from its fold checkpoints and matched the archived warning times on all 44 main recordings.

## Results

| Method | Timely / 26 | Recall | Premature / late / silent | Main alarms (per hour) | Extra UBI alarms (per hour) |
|---|---:|---:|---:|---:|---:|
| V1 | 1 | 3.85% | 8 / 0 / 17 | 0 (0) | 0 (0) |
| Window | 2 | 7.69% | 15 / 0 / 9 | 10 (45.39) | 0 (0) |
| Interval | 3 | 11.54% | 13 / 0 / 10 | 32 (145.26) | 8 (15.13) |
| Window + UBI | 2 | 7.69% | 12 / 0 / 12 | 9 (40.85) | 0 (0) |
| Interval + UBI | 2 | 7.69% | 8 / 1 / 15 | 14 (63.55) | 3 (5.67) |
| Timing margin + UBI | 0 | 0% | 10 / 0 / 16 | 6 (27.24) | 0 (0) |

The interval model's three hits came from two folds. Leads were 2.64, 2.62 and 1.00 seconds. A one-frame safety margin reduces this to 2/26. Its three successes and V1's single success occurred on different videos. An exact two-sided paired sign test on four discordant recordings gives p = 0.625, descriptive only given repeated cohort reuse. The interval model had one more timely warning than the matched window model at a cost of 22 more main control alarms. Adding UBI negatives cut its main control count by 56.25% while losing one timely hit. No model met both research targets. Keep V1 unchanged.

The preliminary scene-change forecast study also failed. The initial rule picked a silent threshold in all five folds. The revised development rule found no feasible active operating point in three forecast folds and four ranking-only folds. Both scored zero timely warnings. They produced 7 and 5 main control alarms respectively. These runs are not evidence of successful prevention.

## Limits and next validation

All cohorts are exploratory after repeated examination. A contact boundary does not verify threatening intent. Recorded-time leads exclude end-to-end processing latency. Even 0 alarms over the combined 2,697.05 seconds gives a one-sided 95% homogeneous Poisson upper bound near 4.0 alarms/hour. A rate below 2.29/hour would require over 78.5 minutes at zero alarms under that assumption, plus representative conditions. Freeze the training choices before a fresh replication and report clock sensitivity and per-domain control exposure. Do not claim validated early prediction.

[Paired results](outputs/interval_transfer_20261219/comparison.json) · [Expanded controls](outputs/interval_normal_20261219/comparison.json) · [Additional replay](outputs/interval_normal_20261219/all_variants_recount.json) · [Margin study](outputs/interval_margin_20261219/comparison.json) · [Forecast audit](outputs/forecast_pilot_20261219_active/comparison.json)

## CPU reproduction from the repository root

Use fresh output directories. The recount script reads the archived folders listed above. The scripts require the existing local feature caches.

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
$run = "outputs/repeat_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $py -B -m src.forecast_pilot --out "$run/forecast"
& $py -B -m src.interval_transfer --out "$run/transfer"
& $py -B -m src.interval_transfer --normal --out "$run/normal"
& $py -B -m src.interval_transfer --normal --margin --out "$run/margin"
& $py -B -m src.interval_recount
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_interval_transfer.py','tests/test_bus_study.py','tests/test_ut_external_results.py','tests/test_redid26_lda.py','tests/test_redid26_hybrid.py','tests/test_redid26_mlp.py']))"
```

21 targeted tests passed, including causality, interval likelihood, split membership and independent counting checks. No production settings, teammate components or default checkpoints changed.
