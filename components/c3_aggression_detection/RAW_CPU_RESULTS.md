# Component 03 · From-scratch CPU study · 13 December 2026

Neither trial met the joint target. No model was promoted.

Two randomly initialized neural models were each fitted with three seeds on original UBI media. Both runs completed with torch.load blocked. No pretrained embeddings, previous AI annotations or new manual reviews were used. Previous results supplied the evaluation roster and archived comparisons. The locked UBI test videos were excluded.

| Split | Recordings | Weak events | No-fight exposure |
|---|---:|---:|---:|
| Fit | 535 | 63 | 3,776 s |
| Development | 195 | 26 | 2,704 s |
| Paired evaluation | 75 | 15 | 3,144 s |

Each fit used 300 weak positive and 9,215 negative windows. The first trial used temporal inputs. The second was a spatial CNN follow-up after the first trial failed. The two trials used different development alarm budgets and do not isolate architecture effects. Both had zero timely development hits at the chosen operating points.

| UBI evaluation | First hits within 1–3 seconds | Premature / late / silent | Control alarms | Observed per hour |
|---|---:|---:|---:|---:|
| V1 archived | 0/15 | 0 / 0 / 15 | 2 | 2.29 |
| Crossfit archived | 2/15 | 5 / 1 / 7 | 14 | 16.03 |
| Temporal trial | 0/15 | 2 / 0 / 13 | 0 | 0 |
| Spatial trial | 0/15 | 0 / 0 / 15 | 0 | 0 |

The target required at least 3 timely first warnings and at most 1 control alarm. Zero control alarms in 52 minutes 24 seconds gives a one-sided 95% Poisson upper bound of 3.43/hour under a constant rate assumption. The true rate has not been shown to be below 2.29/hour. UBI segment starts are weak proxies for contact. Previously examined recordings cannot provide independent confirmation.

Checks passed for matched source IDs, times, archived counts, prefix consistency, source partitioning and first-warning accounting. Three unit tests passed. Outputs under outputs/raw_trial_cpu_v1/run and outputs/raw_trial_cpu_v1/spatial include scratch.pt, development.json and comparison.json.
