# Baseline experiment record

The historical baseline run on the uploaded CSV used a seeded stratified sample of 15,000 patients, separated into train, validation, and test sets by patient identity. Model fitting used a LightGBM binary classifier. The threshold was selected on validation to target 90% specificity and then frozen for test. Subsequent code revisions corrected exact elapsed-time deltas, gap-aware episode counting, imputer feature retention, and target validation. Treat the table below as a historical reference until a fresh run with the current code replaces it.

| Metric | Held-out test result |
|---|---:|
| PR-AUC | 0.0762 |
| ROC-AUC | 0.8431 |
| Sensitivity | 51.0% |
| Specificity | 92.6% |
| Precision | 7.5% |
| Brier score | 0.0113 |
| Alert episode starts per 100 patient-days | 35.3 |

**Interpretation:** the ROC-AUC is reasonably high, but the low precision and substantial alert burden are unacceptable for any operational clinical use. The base rate is low, so precision-recall analysis and alert episode analysis are essential. These results are not external validation and do not establish clinical benefit.

Run the current pipeline with `python scripts/train_and_score.py --data data/raw/Dataset.csv --output artifacts --patients 15000`. Generated `artifacts/metrics.json` is the run-specific source of truth; reruns can vary with library versions, cohort seed, and implementation updates. Do not report the historical table as the latest benchmark.
