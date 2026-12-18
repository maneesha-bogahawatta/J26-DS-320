# UK CCTV gaze study | Component 03

16 December 2026

**Decision.** Use this release for exploratory clip classification only. A paired first-warning comparison with V1 is unavailable. No alert model was deployed or changed.

## Sources and feasibility

The [paper](https://link.springer.com/article/10.3758/s13423-024-02454-y) reports 36 selected 16-second stimuli, with nine clips per category. The researchers withhold the original footage. Their [OSF release](https://osf.io/64am8/?view_only=b4cd298e4cc746c5a5b5f8edd77ac9de) contains gaze-conditioned features. Three MATLAB matrices, one missing-data workbook and nine supporting MATLAB scripts were downloaded to data/uk_osf_64am8 and verified against OSF SHA-256 metadata (588,884,628 bytes). Two auxiliary ZIP archives were not needed. No downloaded MATLAB script was executed.

The 21 observers watched the same clips. The 756 viewer-clip combinations are repeated observations. A contact timestamp cannot be verified from a clip ending before the incident. Neither the filenames nor the supplied feature tensors establish an independent first-contact clock. The release lacks compatible V1 inputs and paired alarm histories. The 27 comparison clips cover 432 seconds and were selected by the researchers. Clip-level mistakes cannot be converted to continuous alarms per hour.

## Exploratory local CPU experiment

Two fixed ridge classification studies used nine folds. Each fold held out one clip per category. Each clip contributed one prediction. Observer measurements for a clip stayed together. No timing labels were generated. The raw saliency sequence and the authors' reshaped matrix were reconciled after accounting for the different category orders. The DCNN category order was confirmed against embedded filenames. Position within a category does not prove the same scene across files. The two analyses are separate, with no feature fusion or selection of a winner.

| Clip classification | Correct | Fight clips correct | Other clips correct | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Saliency | 17/36 | 4/9 | 13/27 | 47.22% | 46.30% |
| AlexNet FC7 | 19/36 | 5/9 | 14/27 | 52.78% | 53.70% |
| Always predict non-fight | 27/36 | 0/9 | 27/27 | 75.00% | 50.00% |

The small difference above 50% balanced accuracy for AlexNet is inconclusive. The same viewers appear across folds and source-level independence beyond the 36 stimuli is unknown. The experiment cannot establish generalization to new observers or continuous footage. Neither model has a measured first-warning recall or false alarm rate. V1 was not run on these data.

## Reproduce from the repository root

```powershell
Set-Location .\components\c3_aggression_detection
$env:OPENBLAS_NUM_THREADS='1'
$python='..\..\outputs\c3_cpu_runtime\python311\python.exe'
& $python -B -m src.uk_gaze_study saliency alexnet
& $python -B -m unittest discover -s tests -p test_uk_gaze_study.py -v
```

Four tests passed. The two JSON outputs are in outputs/uk_gaze_20261216. V1 and locked UBI media were untouched.
