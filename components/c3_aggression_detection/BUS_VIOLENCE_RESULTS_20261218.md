# Bus Violence | CPU feasibility study, 18 December 2026

**Decision.** Retain V1. A paired first-warning comparison is unavailable. Neither an improvement nor a measured 0% recall follows from an empty positive test cohort.

## Source and timing

Foszner et al. (2022), [Bus Violence](https://doi.org/10.5281/zenodo.7044203), version 1.0, non-commercial research with attribution. Archive stored at data/bus_violence_20261218/bus-violence.zip. MD5 e2cf7e55ac63b20bda485186249f4b60 matches Zenodo. All 1,400 MP4s passed member CRC and decoded frame-count checks. No duplicate SHA-256 values. The publisher split contains 560 positives and 560 negatives in training, 140 of each in testing. The files do not establish that different views of the same event are always in the same split.

Publisher recording rate is 25 FPS. All files reported 30 FPS playback and 16 to 48 frames, or 0.53 to 1.60 seconds. All reported times use the file clock. Even at 25 FPS the longest clip would last 1.92 seconds. No stitching, padding or extra manual labels. The publisher's violence category includes staged events other than fights.

## Provisional annotation audit

[CSV](outputs/bus_20261218/provisional.csv) contains all 1,400 files. Frame IDs are zero-based. The CPU YOLO11n-Pose sample interval was four frames. The eight proposals are automatic 2D proximity estimates. They cannot establish real physical contact, identify its first occurrence before the recording, or verify aggression. Six proposals were in training and two in test. The other 692 positive clips had no clear transition (614), ambiguous history (58), or ambiguity at the start (20). All 700 publisher negatives have blank times. No proposal was verified.

## What ran

- The CPU experimental clip-start classifier used only the first observation. Its two positive training examples had estimated times of 1.067 and 1.200 seconds. There were 475 negative training clips. Test proposals at 0.4 and 0.8 seconds left zero eligible positives. This pilot produced zero flags across 117 eligible negative clips (176.43 s). This is a one-decision-per-clip check with a severe class imbalance. It is not a continuous false alarm benchmark.
- V1 availability was checked against the saved threshold and existing timing functions. Of 1,400 clips, 488 had no usable RGB window and 912 had only one. The upper-bound timing check found no opportunity to issue an alert. V1 inference was not run. No synthetic predictions were counted as measurements.
- Separate CPU full-clip classifier, using the publisher's labels only, gave 57 true positives, 83 misses, 48 false positives and 92 true negatives. Accuracy 53.21%, precision 54.29%, recall 40.71%. This measures clip classification only. The 48 false positives cannot be treated as early alarms.
- Six targeted tests passed. All study outputs are isolated under outputs/bus_20261218. Existing models and locked data were unchanged.

## PowerShell replay from repository root

Use the verified local archive and pose cache. Running the study again refreshes the experimental reports and checkpoints.

```powershell
Set-Location components/c3_aggression_detection
$py = "../../outputs/c3_cpu_runtime/python311/python.exe"
& $py -B -m src.bus_frames
& $py -B -m src.bus_study
& $py -B -m src.bus_prefix
```

A paired comparison needs longer contiguous recordings with pre-contact history, separate incidents across splits, and uninterrupted no-fight exposure.
