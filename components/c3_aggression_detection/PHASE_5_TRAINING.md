# Phase 5 | Can matching motion improve first warnings?

**Retain Motion Guard as the research reference.** The primary matched model missed the 1–3 second window in all 26 cases. A follow-up using recent scene history recovered one case already caught by Motion Guard. No dashboard or default weights changed.

## CPU development results

The first alert on the source clock counts. An alert more than three seconds early consumes the opportunity even if another alert is timely. Each of 26 previously studied Re-DID videos has one held-out prediction. Each of 68 control recordings has one designated evaluation pass, totalling 4,817.05 seconds (1.338 hours). Control labels are imperfect. One additional alarm changes the rate by 0.747/h. These figures exclude processing and delivery delay.

| Method | Timely / 26 | Recall | Early | Late | Silent | Assigned alarms | Assigned alarms/h | Mean alarms/h over five passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Archived V1 | 1 | 3.85% | 8 | 0 | 17 | 1 | 0.75 | unavailable |
| Archived Motion Guard | 5 | 19.23% | 3 | 0 | 18 | 1 | 0.75 | 1.79 |
| Matched RGB | 0 | 0% | 0 | 1 | 25 | 1 | 0.75 | 0.45 |
| All earlier windows | 0 | 0% | 0 | 1 | 25 | 0 | 0 | 0 |
| Static prompt averages | 0 | 0% | 1 | 0 | 25 | 4 | 2.99 | 5.53 |
| Matched RGB plus pose | 0 | 0% | 1 | 1 | 24 | 1 | 0.75 | 0.45 |
| Recent-scene adjustment, exploratory | 1 | 3.85% | 0 | 0 | 25 | 1 | 0.75 | 0.60 |

Five passes reuse the same controls. They measure sensitivity to training splits and do not extend independent exposure. V1 has only one archived control pass. Do not compare its assigned rate to five-pass averages. Training and test footage differ in camera perspective and motion. This is a development comparison and cannot validate deployment or novelty.

## Why the scores failed

The matched model's only fight alert occurred 0.24 s before contact in recording 015. The second approach removed the mean of up to ten preceding usable decisions from the prompt levels, resetting on missing history. Its warning in 023 preceded contact by 1.414 s. Motion Guard already warned on 023 about 2.69 s ahead. Adding both streams would introduce an extra assigned control alarm without recovering another fight.

For each held-out fight with both usable periods, compare each score inside the 1–3 s interval to every score more than three seconds before contact. Count ties as half, then average by recording. Across 25 comparable sources, the matched model won 49.00% of comparisons and the adjusted model won 50.30%. The target peak exceeded the earlier peak in only 4 and 3 cases respectively. A constant threshold cannot give a timely first crossing if an earlier score already equals or exceeds the target maximum. This limits what threshold changes alone can achieve. One recording lacked a usable comparison and remains in the recall denominator.

## Architecture and experiment controls

- Use existing frozen 512-dimensional single-frame CLIP embeddings and ten project text contrasts. Take four consecutive samples at roughly 2.5 Hz. Reset on a shot change or gap above 0.65 s. No time-to-contact enters the prediction features.
- Combine ten recent two-frame averages, ten changes against the preceding two frames, ten single-step changes and ten absolute two-block changes. Static uses only the averages. The optional variant appends maximum pair closeness, hand proximity, closing and mutual approach from the existing tracker, zero when unavailable. This is a simple pose ablation. The [coverage audit](PHASE_4_DATASETS.md) found only three recordings supporting two sufficiently long histories of the same pair, so this does not establish response timing.
- Match each target to up to three disjoint-from-target earlier windows in the same source, using Euclidean distance on average embedding step length and net displacement. Comparison windows can overlap one another. Earlier behaviour has uncertain risk. Uniform uses every eligible earlier window. This four-observation experiment has different eligibility from the duration-based Phase 4 audit.
- Train a linear score using source-balanced logistic ranking, a half-weighted term contrasting targets against smooth peaks of negative training sources and 0.15 squared-weight regularisation. Standardise on normal training recordings, clip at ±4. Use deterministic double-precision CPU L-BFGS, zero initialisation, strong Wolfe search and at most 60 iterations.
- Five existing source folds. Each fold contributed 16 matched training fights. Set each threshold to the maximum score on its development controls. Apply a strict crossing and five-second cooldown. Four development fights per fold do not determine thresholds. Replay all eligible decision times on held recordings. No test threshold fitting or new annotation.
- The follow-up reproduced all primary alert lists from saved weights. Eleven focused tests passed. Neither run measured live CPU latency. Keep the locked UBI test sealed and retain operator review for all alerts.

## Reproduce from components/c3_aggression_detection

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m unittest discover -s tests -p test_phase5_rank.py -v
& $py -B -m src.phase5_trial
& $py -B -m src.phase5_relative
```

[Training](src/phase5_rank.py) · [Fold runner](src/phase5_trial.py) · [Follow-up](src/phase5_relative.py) · [Tests](tests/test_phase5_rank.py) · [Primary results](outputs/phase5_rank_v1/results.json) · [Diagnostics](outputs/phase5_relative_v1/report.json)

Phase 6 should assess the retained baseline and candidate with fixed thresholds, clearly defined event and window metrics, placebo timing, latency and separate transfer cohorts. The cached pre-contact streams stop before contact, so they cannot measure post-contact detections.
