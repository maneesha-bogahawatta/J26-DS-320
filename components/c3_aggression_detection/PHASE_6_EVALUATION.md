# Component 03 | Can the system warn before first physical contact?

**Retain Motion Guard as the research reference.** It issued 5 timely first warnings in 26 recordings. The matched RGB model issued none. These experiments do not support deployment or a claim of reliable 1–3 second prediction. The new evidence concerns why the candidate fails.

## First warnings on the source clock

Five source-separated development folds used [published Re-DID contact boundaries](https://loki.disi.unitn.it/~ReDID/). Each of 26 fights and 68 controls contributed one assigned pass. Controls cover 4,817.05 seconds (1.338 h). Labels on controls are imperfect. Previously inspected recordings limit generalisation. The locked UBI test was excluded.

| Frozen policy | First warning 1–3 s early | Premature / late / silent | Precision | Recall | F1 | Control alarms/h | Median timely lead |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 1/26 | 8 / 0 / 17 | 10.00% | 3.85% | 5.56% | 0.75 | 2.03 s |
| Motion Guard | 5/26 | 3 / 0 / 18 | 55.56% | 19.23% | 28.57% | 0.75 | 1.93 s |
| Matched RGB | 0/26 | 0 / 1 / 25 | 0% | 0% | 0% | 0.75 | — |
| Scene-adjusted RGB | 1/26 | 0 / 0 / 25 | 50.00% | 3.85% | 7.14% | 0.75 | 1.41 s |

A hit requires the first alarm to precede contact by 1 to 3 seconds inclusive. A mistimed first alarm uses the recording's opportunity and counts against precision and recall. Precision equals hits divided by fight recordings with any first alarm plus all control alarm episodes. Recall includes silent recordings. This is a study-specific event measure. Its class mix differs from real CCTV. Each policy had one assigned control alarm, so a single extra alarm adds 0.747/h. The [five-pass means](PHASE_5_TRAINING.md) use repeated controls and differ from these assigned rates.

Motion Guard's five source leads were 1.40, 1.84, 1.93, 2.21 and 2.69 s. Its three premature leads were 6.23, 18.33 and 36.24 s. In a post-hoc check restricted to 22 recordings with at least nine seconds of context, four hits aligned with contact and one aligned with a placebo boundary five seconds earlier. This single shift is descriptive. It cannot establish a causal effect or rule out clip-position bias.

## Can the model locate escalation?

The [replay](src/phase6_replay.py) verified the archived alert lists for both RGB variants on 366 passes each (26 fights plus five runs of the same 68 controls). It retained one designated pass per source for ranking. The classifier margin is score minus its own fold threshold. Margins from different folds need not be calibrated to the same scale.

| Candidate | Pooled decision AUROC | Average precision | Target vs other control recordings | Target vs earlier in same recording |
|---|---:|---:|---:|---:|
| Matched RGB | 0.6531 | 0.0243 | 0.7573 | 0.4900 |
| Scene-adjusted RGB | 0.5386 | 0.0217 | 0.5473 | 0.5030 |

The first two columns use 127 usable target decisions and 13,859 earlier or control decisions. Target prevalence was 0.91%. Exclude the last second before contact and 282 unavailable decisions, all outside the target. AP uses precision at each recall increment with tied scores grouped. V1 and Motion Guard supplied alarm lists in this comparison. Their full policy score curves were unavailable, so no continuous AUROC or AP was inferred from the alarms.

The last two columns use identical target decisions in 25 recordings with usable earlier observations. Compare the target against each same-fold control separately and average equally across controls, then fights. Repeat against all earlier eligible scores in its own recording. Ties receive half credit. The matched model lost 26.72 percentage points when the reference changed. Background or source differences are plausible explanations. These comparisons cannot isolate their cause.

## A testable contribution for the research paper

**Proposed contribution:** quantify how much apparent pre-contact separation survives within-recording comparison, then bound how many first warnings the score sequence can support. [Earlier AUC auditing](https://arxiv.org/abs/2608.11985) and [VA30](https://github.com/nathangamache/violence_anticipation) already address related bias. [Early event prediction](https://chilold.ahli.cc/static/proceedings/2024/yeche24.pdf) also has prior work. The paired findings below are specific to this study. No claim of worldwide methodological priority is justified.

For strict score > threshold, let E be the largest usable score more than three seconds before contact and W the largest inside the warning interval. A timely first crossing requires E ≤ threshold < W. Missing earlier scores give E = −∞. Missing target scores or W ≤ E make a timely first crossing impossible. Count the maximum overlap of feasible half-open intervals within each fold. The diagnostic uses known outcomes retrospectively, ignores control alarms and exports no selected threshold. It applies only to these fixed score sequences, a constant threshold and immediate first crossing.

| Candidate | Recordings where no constant threshold works | Upper bound with a separate threshold per recording | Upper bound with one threshold per fold | Achieved |
|---|---:|---:|---:|---:|
| Matched RGB | 21 | 5/26 | 5/26 | 0/26 |
| Scene-adjusted RGB | 22 | 4/26 | 3/26 | 1/26 |

Even this optimistic per-fold bound only ties Motion Guard for the matched candidate. A future model needs to change the order of scores within each recording. Lowering the cutoff alone cannot make this model outperform Motion Guard on this cohort. The small sample and repeated experimentation require replication on independent footage.

## Transfer and latency

- **UCF-Crime.** Re-decoded 14 previously studied prefixes, 498 decisions, using frozen fold 0 for both RGB variants. Both first fired at 6.4 s in Fighting049, 13.9 s before its 20.3 s activity annotation. Both stayed silent elsewhere. Archived V1 and Motion Guard were silent on all 14. All four scored 0/14 timely against this proxy. [These activity labels](UCF_SHORT_TRANSFER_RESULTS.md) cannot establish physical contact or no-fight exposure.
- **Control transfer.** The 50 UBI normal recordings span 4,024 s. V1, Motion Guard and scene-adjusted RGB each produced one alarm (0.89/h), matched RGB zero. On 16 Avenue training recordings (613.12 s), all produced zero. On two Re-DID dancing clips (179.93 s), only matched RGB fired once (20.01/h). These short, mixed control sets do not establish field rates.
- **Measured CPU service time.** UCF median 255 ms, 95th percentile 393 ms, maximum 598 ms. 23/498 decisions took over 400 ms. This unpaced serial measurement includes intervening frame reads, scene checks, shared CLIP inference and both RGB heads. It excludes initial model setup, network, queueing, UI and operator response.
- **Motion Guard timing.** Rechecked archived [paced CPU traces](SINGLE_PASS_DELIVERY_20261225.md) for 2,124 decisions. Median frame-to-console lag was 211 ms, 95th percentile 2.04 s and maximum 3.44 s. Five timely console leads ranged from 1.19 to 2.53 s, median 1.69 s. This is a different clock and workload from the UCF service benchmark. Live camera delivery remains unverified.

Keep every warning subject to human review. No face recognition or identity attribution. Limit access to evidence. Differences by lighting, crowding, occlusion and camera angle need larger cohorts with reliable metadata. No new human labels, deployment changes or checkpoint updates were made.

## Reproduction

From components/c3_aggression_detection in PowerShell with the existing caches and environment:

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m unittest discover -s tests -p test_phase6_metrics.py
& $py -B -m src.phase6_replay
& $py -B -m src.phase6_metrics
& $py -B -m src.phase6_contrast
& $py -B -m src.phase6_ceiling
& $py -B -m src.single_pass_timing
& $py -B -m src.phase6_transfer --output "outputs/phase6_evaluation_v1/transfer_$(Get-Date -Format yyyyMMdd_HHmmss).json"
```

The six focused tests cover timing boundaries, ties, missed evidence, first alarms, false alarm exposure and interval overlap. After the original benchmark an output path option and overwrite guard were added, so the archived script hash predates that CLI change. Inference is unchanged.

[Metrics](outputs/phase6_evaluation_v1/metrics.json) · [Within-video comparison](outputs/phase6_evaluation_v1/contrast.json) · [Threshold limits](outputs/phase6_evaluation_v1/ceiling.json) · [UCF traces](outputs/phase6_evaluation_v1/transfer.json) · [Frozen scores](outputs/phase6_evaluation_v1/scores.json)
