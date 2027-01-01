# Component 03 · Paired CPU comparison · 13 December 2026

V2 was trained locally on the same 79 positive and 769 negative training windows as provisional V1. No new human annotations. The trial changed the weighting of existing training examples. The default checkpoint remains unchanged. There is no measured improvement.

| Evaluation | V1 | V2 |
|---|---:|---:|
| Reused Re-DID full-history first warnings 1–3 s before contact | 1/6 | 1/6 |
| Premature / late first warnings | 4 / 1 | 4 / 1 |
| Newly processed UBI weak onset, separate proxy | silent | silent |
| Additional cached Re-DID short history, separate | 14.69 s late | 14.69 s late |
| Original weak controls, 1,200 s | 0 alarms | 0 alarms |
| Additional cached weak controls, 704 s | 0 alarms | 0 alarms |
| Six newly processed weak controls, 112 s | 0 alarms | 0 alarms |

The newly processed UBI fight recording has a publisher segment onset only. It had 77 scored windows out of 80. The separate short-history Re-DID recording has only 2.86 seconds before contact and had been examined in an earlier project experiment. Neither is a new full-history contact reference. Recall on fresh eligible contact recordings is unavailable. Replay timing excludes processing latency.

Observed control rate was zero over 33 min 36 s for each model. Under a constant-rate Poisson assumption the one-sided 95% upper bound is 5.35 alarms/hour. Do not infer zero deployment risk.

Three pilot test functions passed via direct invocation. Checked paired split IDs, source separation, encoder provenance and manifest hashes. No locked test footage used. The embedded Python dependency path was corrected and feature extraction completed using the cached inputs.

Files: outputs/provisional_cpu_trial_v2/paired.json, results.json, experimental_head.pt and outputs/fresh_proxy_trial_v2/plan.json.
