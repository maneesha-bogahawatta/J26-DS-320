# Does learning the order of motion stabilise warnings?

**Keep Motion Guard unchanged.** The new CNN contributed zero timely warnings. On a 200 ms sampling shift it added two control alarms, both in fold 4. The result does not support deploying this branch.

## First warning before the published Re-DID boundary

26 development fights, 68 weak controls, 4,817.05 unique control seconds. One assigned fold per control. Each clock is a separate replay of the same footage. Stable means timely on both clocks. The shifted clock changes the frames observed.

| Policy | Original timely | Shifted timely | Stable | Control alarms/h original / shifted |
|---|---:|---:|---:|---:|
| Motion Guard | 5/26 | 2/26 | 2/26 | 0.75 / 1.49 |
| Guard plus order margin on older paired CNN | 5/26 | 2/26 | 2/26 | 0.75 / 2.24 |
| Guard plus new order-trained CNN | 5/26 | 2/26 | 2/26 | 0.75 / 2.99 |
| New order-trained CNN alone | 0/26 | 0/26 | 0/26 | 0 / 1.49 |

Both new control alarms came from shifted samples, Avenue 07 at 32.6 s and dancing 003 at 58.6 s. The older paired CNN added one on Avenue 02. Motion Guard's original three premature warnings and shifted three premature plus one late warning remained. V1 had 1/26 at 0.75 alarms/h on the original schedule in the [previous comparison](BALANCED_PAIR_RESULTS.md). No shifted V1 estimate is inferred here.

## What changed

Trained 15 CPU models across five source-held folds and seeds 7, 17 and 27. Each input consists of three local optical flow maps. Subtract the stronger of two counterfactual scores from the observed score. One reverses map order without negating vectors. The other repeats the last map. Training rewards evidence at a matched instant across both schedules, using the weaker positive view versus the hardest negative. Earlier portions of the same video receive extra weight. Only training uses paired clocks. Inference needs one past-only stream.

Training positives use 1.2–3.2 s before published onset, earlier negatives over 4.2 s. Neither is an independently verified aggression cue. Thresholds use the maximum of zero, both development normal schedules and existing extended training normals. Each branch runs the causal novelty check and the combined replay uses a five-second cooldown. No new manual labels, locked test tuning, dashboard edits or default checkpoint changes.

## Why the model failed

On 24 eligible held fights, the mean fraction of earlier observations outranked by a target observation was 44.3% original and 44.8% shifted, giving ties half credit. On training appearances the corresponding figures were 58.3% and 54.5%. These diagnostics use the training windows. No held 1–3 s window crossed the cutoff even before the novelty check. Relaxing that check cannot recover any target-window warnings. Fold 2 had the lowest cutoff but both additional alarms occurred in fold 4.

The new head alone took 2.79 ms median and 3.65 ms at the 95th percentile over 500 cached tiles. This excludes decoding, optical flow, existing model inference and notification. Simulated fixed delivery delays of 200 and 400 ms left timely counts unchanged. Real end-to-end latency for this branch remains unmeasured.

The next experiment should target the RGB contrast branch, which supplied four of the original five timely detections without help from local motion. Check the influence of camera motion and participant visibility before attributing any alert to aggression.

## Reproduction from Component 03

```powershell
$py = '../../outputs/c3_cpu_runtime/python311/python.exe'
& $py -B -m src.arrow_motion
& $py -B -m src.arrow_trial
& $py -B -m src.arrow_audit
& $py -B -c "import sys;sys.path.insert(0,'outputs/xd_external_20261217/testdeps');import pytest;sys.exit(pytest.main(['-q','-p','no:cacheprovider','tests/test_arrow_motion.py','tests/test_motion_tiles.py','tests/test_paired_tiles.py','tests/test_motion_recurrence.py','tests/test_shifted_recurrence.py']))"
```

32 focused tests passed. [Event log](outputs/arrow_motion_v1/trial/events.json) · [Timing sensitivity](outputs/arrow_motion_v1/trial/summary.csv) · [Ranking diagnostic](outputs/arrow_motion_v1/trial/diagnosis.csv) · [Head latency](outputs/arrow_motion_v1/trial/latency.json).
