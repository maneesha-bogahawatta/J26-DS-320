# CUHK Avenue external control comparison

16 December 2026. Both archived models produced zero alarms during the same 613.12 seconds. The study cannot establish a winner or a reduction relative to earlier UBI results.

## Data and results

The [official CUHK Avenue release](https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html) describes the 16 training videos as normal footage with some outliers. They were used solely as external controls. The 21 mixed test videos were excluded. No new manual labels were added. The recordings have no confirmed first-contact endpoint for this study.

| Model | Videos | Frames | Alarms | Observed alarms/hour | First-contact recall |
|---|---:|---:|---:|---:|---|
| V1 | 16 | 15,328 | 0 | 0.00 | N/A |
| Crossfit | 16 | 15,328 | 0 | 0.00 | N/A |

The video headers reported 25 fps, giving 10 minutes 13.12 seconds. Both runs covered 1,494 of 1,542 decision points (96.89%). The rate denominator is full playback duration. Under a constant Poisson rate assumption, zero observations give a one-sided 95% upper bound of 17.59 alarms/hour for each model. The two runs share footage and cannot be counted as double the exposure.

## Verification

The downloaded 813,227,845-byte ZIP passed CRC checks. Its SHA-256 is fc9cb8432a11ca79c18aa180c72524011411b69d3b0ff27c8816e41c0de61531. All 16 extracted AVIs matched the complete ZIP byte for byte. Both checkpoint hashes were distinct. All clip counts reconciled to the totals in [comparison.json](outputs/avenue_controls_20261216/comparison.json). Four evaluation tests passed. A missing optional tqdm import was logged during CPU processing. All 16 files finished successfully using local assets. No retraining, checkpoint edits, dashboard changes or locked UBI access occurred.

## UK footage

The [UK CCTV study, declarations](https://link.springer.com/article/10.3758/s13423-024-02454-y#declarations) explicitly withholds the footage and stimuli for confidentiality. Its [OSF access link](https://osf.io/64am8/?view_only=b4cd298e4cc746c5a5b5f8edd77ac9de) concerns derived visual features and saliency indices. No UK video was downloaded.
