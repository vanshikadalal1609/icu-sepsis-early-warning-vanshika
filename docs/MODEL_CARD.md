# Model Card: ICU Sepsis Early-Warning Research Prototype

## Intended use
Educational and retrospective research only. This model is not a medical device and is not intended to diagnose sepsis, guide treatment, trigger clinical alarms, or prioritize real patients.

## Dataset
Public PhysioNet/CinC Challenge 2019 training data: hourly ICU vital signs, laboratory values, demographics, and SepsisLabel. Source CSV is not redistributed from this repository.

## Prediction target
The first positive SepsisLabel hour plus six hours is used as an estimate of annotated onset. The model estimates whether this onset occurs in the next six hours. Rows at or after inferred onset are excluded. This is not an exact reproduction of the official Challenge scoring procedure.

## Validation
Patient-level stratified train/validation/test split. No patient appears in more than one split. Imputation is learned on training data only. Threshold selection uses validation data only; held-out test is evaluated once. Six-hour deltas require an exact six-hour elapsed-time match. Alert episodes restart after gaps in the hourly record.

## Baseline result — previous experiment
A previously completed 15,000-patient experiment reported held-out PR-AUC 0.0762, ROC-AUC 0.8431, sensitivity 0.510, specificity 0.926, precision 0.075, and Brier score 0.0113. Its threshold was selected on validation to target 90% specificity. The previous alert burden estimate was approximately 35.3 episode starts per 100 patient-days.

**Important:** These are baseline reference values from the earlier experiment, not a verified result for the latest code revision. Rerun `scripts/train_and_score.py` and update this section from the newly generated `artifacts/metrics.json` before treating the latest code as benchmarked.

## Fairness and subgroup assessment
`scripts/bias_audit.py` computes held-out age- and gender-stratified performance, including subgroup sample sizes, prevalence, PR-AUC, sensitivity, specificity, and precision. These are descriptive screening metrics only. They do not establish fairness, causality, or safety; small groups and differences in measurement practice can make estimates unstable.

## Key limitations
Low precision and high alert burden in the baseline, internal holdout only, no external hospital validation, no prospective evaluation, and no clinician workflow or impact study. Missingness can encode hospital workflow and measurement practice. Dataset shift is likely.
