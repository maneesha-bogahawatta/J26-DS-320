# Can movement order improve first-contact warnings?

**Keep Motion Guard unchanged.** The chronological model had zero timely first warnings. A separate model ignoring order caught two recordings missed by Motion Guard. An exploratory union gained those two hits but produced 12 additional alarms in just 1.338 control hours. It is unsuitable for promotion.

## Paired development comparison

All methods use the same 26 Re-DID recordings and one assigned pass on each of 68 weak controls. First warning uses the source clock, 1–3 seconds inclusive before the published first contact. A premature alert consumes the chance for a hit. Control episodes have a five-second cooldown. The [Phase 6 report](PHASE_6_EVALUATION.md) defines the event metrics.

| Policy | Timely | Premature | Silent | Recall | Precision | F1 | Control alarms | Alarms/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1, archived | 1 | 8 | 17 | 3.85% | 10.00% | 5.56% | 1 | 0.75 |
| Motion Guard, archived | 5 | 3 | 18 | 19.23% | 55.56% | 28.57% | 1 | 0.75 |
| Chronological | 0 | 1 | 25 | 0% | 0% | 0% | 5 | 3.74 |
| Order-independent | 2 | 5 | 19 | 7.69% | 10.53% | 8.89% | 12 | 8.97 |
| Either branch, post-hoc | 7 | 6 | 13 | 26.92% | 26.92% | 26.92% | 13 | 9.72 |

The combined policy merges the archived Motion Guard and order-independent alarms and reapplies cooldown. The additional leads were 2.552 s on 006 and 2.800 s on 019. These are source timestamps, excluding compute and operator delivery. The decision to examine the union followed inspection of the results. No independent performance claim follows.

## Controlled experiment

Reused 126 checked motion caches and five existing source folds. Each decision used a fixed crop selected by the existing motion tracker over three valid, same-shot camera-compensated flow fields spanning approximately 0.8 s. The spatial summaries measure magnitude, directional disagreement, convergence, spread and horizontal/vertical strength. They do not establish who moved or why.

Eight means and eight maxima are identical across permutations. The chronological head adds eight endpoint differences, eight changes in slope and eight signed areas describing the order in which motion properties change. The order-independent head zeroes these extra features before fitting. Both use the Phase 5 CPU ranking loss, three earlier windows matched by movement magnitude and disagreement, and the maximum development control score as a strict threshold. Each fold had 15–16 usable training fights. Evaluation includes missing observations. The five shuffled trials reuse the chronological weights and cutoff. No shuffle was selected as a new model.

| Order, oldest is 0 | Timely | Control alarms | Pooled AUROC | AP | Within-recording win rate |
|---|---:|---:|---:|---:|---:|
| 012 | 0 | 5 | .7435 | .0263 | .5036 |
| 021 | 0 | 1 | .7459 | .0242 | .5110 |
| 102 | 0 | 0 | .7735 | .0279 | .5312 |
| 120 | 0 | 3 | .7456 | .0246 | .5053 |
| 201 | 0 | 5 | .7640 | .0271 | .4966 |
| 210 | 0 | 5 | .7530 | .0240 | .4876 |
| Order-independent | 2 | 12 | .7530 | .0277 | .5502 |

Ranking used 116 eligible target decisions and 13,613 earlier or control decisions. There were 539 unavailable decisions including 11 in the target band. Recording 023 had no usable target decision. Within-recording comparisons used the 24 recordings with both periods. For 20 of 26 fights the chronological scores could not yield a timely first crossing at any fixed cutoff. The diagnostic upper bound with a separate threshold per fold was five hits even ignoring false alarms. These findings apply to the tested features and short histories only.

## Transfer and limitations

Frozen fold 0 produced no timely warnings in 14 UCF-Crime activity prefixes under any ordering. The chronological head stayed silent on all 14. The order-independent head fired twice prematurely. Activity starts are proxies for first contact. On ten separate long UBI validation controls (2.741 h), chronological produced one alarm (0.36/h), order-independent three (1.09/h). Controls have been examined before. The post-hoc union was only evaluated on the assigned development cohort.

The new models use anonymous motion fields. No changes to dashboards, deployed weights or human annotations. Require human review for every candidate. Future work should test a false-alarm control on distinct development sources before checking new footage. Avoid rules chosen specifically for 006 or 019.

## Reproduce from Component 03

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m unittest discover -s tests -p test_movement_order_trial.py -v
& $py -B -m src.movement_order_trial
& $py -B -m src.movement_order_audit
```

Five checks passed covering reflection, permutation invariance of static summaries, reversal, prefix causality with shot reset and empty observations.

[Training](src/movement_order_trial.py) · [Tests](tests/test_movement_order_trial.py) · [Raw scores](outputs/movement_order_v1/results.json) · [Timing comparisons](outputs/movement_order_v1/comparison.json) · [Transfer](outputs/movement_order_v1/transfer.json) · [Exploratory union](outputs/movement_order_v1/union.json)
