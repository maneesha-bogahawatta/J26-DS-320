# CAVIAR frozen RGB transfer diagnostic

13 December 2026 · local CPU · Component 03

## Result

The frozen RGB candidate did **not** improve the 1–3-second warning result on the fixed CAVIAR pilot. The current ST-GCN research policy warned in one of four acted fight scenes; RGB warned in none. RGB produced no alerts on two meeting scenes, while ST-GCN produced one. These are **publisher fighting-state boundary** measurements, not verified first-physical-contact or human-verified aggression measurements.

| Frozen policy | Scored decisions, fight scenes | Fight scenes with a warning 1–3 s before fighting-state onset | Meeting-scene alerts |
|---|---:|---:|---:|
| Current ST-GCN, YOLO11n-Pose .10/960 | 19/80 | 1/4 | 1 across 16 s |
| V-JEPA 2.1 RGB mean-ranking probe | 68/80 | 0/4 | 0 across 16 s |

The RGB model scored 17 of 20 decisions in each scene; the first three have insufficient causal RGB history. Its highest raw score across the fight scenes was 0.4753, below its unchanged development-selected threshold of 0.7600. The ST-GCN alert occurred at 10.4 s in `Fight_RunAway1`, 2.36 s before the publisher's fighting-state onset. These four acted scenes and 16 seconds of controls are too small for a reliable false-alarms-per-hour estimate. The policy's `contact_*` output field names are inherited from a general replay function; here they refer only to the CAVIAR fighting-state boundary.

## Method

- Six existing CAVIAR scenes: four acted fight scenes and two meeting controls. Video hashes and source timebases were verified against `data/caviar_pilot_v1/audit.json`.
- Same eight-second recorded-video ranges and 0.4-second decision grid for both models. RGB uses eight past/current frames per decision. No future frames enter features.
- ST-GCN scores came from the existing `.10/960` CAVIAR pose run. RGB embeddings came from the pinned V-JEPA 2.1 ViT-B/16 CPU encoder; the frozen mean-ranking readout and both frozen thresholds were reused unchanged.
- No CAVIAR fitting, threshold selection, manual labeling, or locked-test use. No model or dashboard was promoted.

## Interpretation and next gate

RGB removes the pose-coverage bottleneck on this diagnostic, but its frozen scores remain too low to warn. The target of reliable 1–3-second warning before **first physical contact** is still unproven. An eligible next model experiment would need source-separated pre-event examples with explicit contact/cue timing and enough non-fight exposure to measure false alarms. The CAVIAR state boundary cannot supply that ground truth. Existing default ST-GCN remains unchanged.

## Reproduce

From `components/c3_aggression_detection` in PowerShell:

```powershell
& ..\..\outputs\c3_cpu_runtime\python311\python.exe -B -m src.caviar_rgb_transfer --out outputs/caviar_rgb_transfer_new
```

Use a fresh output directory. Receipts and source-level timelines are in `outputs/caviar_rgb_transfer_v3/result.json` and `outputs/caviar_rgb_transfer_v3/timelines.json`; exact input windows and embeddings have their own SHA-256 receipts under `outputs/caviar_rgb_transfer_v3/inputs` and `features`.
