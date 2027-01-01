# Independent data screen and paired reference check

16 December 2026

## Sources

* [UK CCTV study](https://link.springer.com/article/10.3758/s13423-024-02454-y). Nine pre-fight clips and 27 matched comparison clips. The authors show 16 seconds before the violent incident. A publicly downloadable package with original recordings and separately documented first-contact times could not be confirmed.
* [CDC26](https://mivia.unisa.it/cdc2026/). UCF-Crime derivatives with event annotations. Training access involves a form. The published description does not establish first physical contact as the start of every fight. No form was submitted.
* [CUHK Avenue](https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/dataset.html). The official dataset ZIP responded HTTP 200, application/zip, 813227845 bytes. This was a header check only. The 16 training videos are potential external normal-footage controls. The authors mention outliers. There is no documented fight-contact endpoint. Do not treat the controls as certified fight-free or merge them into UBI. Independence by file content remains untested.

No qualifying replacement for the already examined Re-DID full-history recordings was confirmed.

## Paired check on existing outputs

The archived UBI records in outputs/crossfit_cpu_v1/comparison.json were paired by source. See [the label reconciliation](UBI_LABEL_RECONCILIATION.md) for clock and duration checks. Of 15 weak event starts, two were timely for Crossfit alone, none for V1 alone, and 13 for neither. The exploratory two-sided exact McNemar p-value is 0.50. This cannot establish improvement or equivalence. Both models were assessed repeatedly on this cohort.

Of 60 controls, 2 had at least one V1 false alarm and 7 had at least one Crossfit false alarm. Counting all alarms gives 2 and 14 respectively in 3,144 seconds. These are distinct measures. Neither is verified first-contact recall.

No model retraining, new video inference, threshold tuning, deployment, or locked test access took place.
