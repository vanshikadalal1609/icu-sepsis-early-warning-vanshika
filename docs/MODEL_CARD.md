# Model Card: ICU Sepsis Early-Warning Research Prototype

## Intended use
Educational and retrospective research only. This model is not a medical device and is not intended to diagnose sepsis, guide treatment, trigger clinical alarms, or prioritize real patients.

## Dataset
Public PhysioNet/CinC Challenge 2019 training data: hourly ICU vital signs, laboratory values, demographics, and SepsisLabel. Source CSV is not redistributed from this repository.

## Prediction target
The first positive SepsisLabel hour plus six hours is used as an estimate of annotated onset. The classifier estimates whether this onset occurs in the next six hours using pre-onset rows only. Complete patient timelines are separately scored with the official PhysioNet/CinC 2019 evaluator for normalized utility. This six-hour pre-onset classifier target is not identical to the official challenge label/utility window.

## Hyperparameter tuning
Optional Optuna search uses StratifiedGroupKFold only within the training-patient partition. Patient IDs are groups; imputation and negative downsampling are fit independently within each fold. The validation and test patient partitions are excluded from tuning.

## Validation
Patient-level stratified train/validation/test split. No patient appears in more than one split. Imputation is learned on training data only. Threshold selection uses the official PhysioNet normalized utility on validation timelines, constrained to at least 90% pre-onset specificity; 90% and 95% specificity operating points are reported separately. The held-out test is evaluated once with the selected threshold. Inferred onset hour is preserved strictly as evaluation metadata and excluded from model predictors. Patient-level detection rate and lead time are measured only within the six-hour event window; false-alert share is reported for never-septic patient-hours. Six-hour deltas require an exact six-hour elapsed-time match. Alert episodes restart after gaps in the hourly record. Post-onset hours are not counted as early-warning alerts, but the full observed ICU stay contributes to the patient-day exposure denominator.

## Model comparisons and uncertainty
The current training pipeline compares LightGBM with a scaled, class-weighted Logistic Regression baseline and a partial NEWS2-inspired clinical score. The NEWS2-inspired score requires at least four observed components, omits consciousness/GCS, and uses FiO2 as an imperfect supplemental-oxygen proxy; it must not be described as the validated NEWS2 instrument. LightGBM and baseline PR-AUC and official normalized utility test metrics are accompanied by patient-cluster bootstrap percentile 95% confidence intervals. The pipeline defaults to 200 resamples for development; use 1,000 for final reporting.

## Baseline result — previous experiment
A previously completed 15,000-patient experiment reported held-out PR-AUC 0.0762, ROC-AUC 0.8431, sensitivity 0.510, specificity 0.926, precision 0.075, and Brier score 0.0113. Its threshold was selected on validation to target 90% specificity. The previous alert burden estimate was approximately 35.3 episode starts per 100 patient-days.

**Important:** These are baseline reference values from the earlier experiment, not a verified result for the latest code revision. Rerun `scripts/train_and_score.py` and update this section from the newly generated `artifacts/metrics.json` before treating the latest code as benchmarked.

## Fairness and subgroup assessment
`scripts/bias_audit.py` computes held-out age-, gender- and ICU-unit-flag subgroup performance, including AUROC and sensitivity with patient-cluster bootstrap 95% confidence intervals, plus subgroup sample sizes, prevalence, PR-AUC, specificity and precision. These are descriptive screening metrics only. They do not establish fairness, causality, or safety; small groups and differences in measurement practice can make estimates unstable.

## Key limitations
Low precision and high alert burden in the baseline, internal holdout only, no external hospital validation, no prospective evaluation, and no clinician workflow or impact study. Missingness can encode hospital workflow and measurement practice. Dataset shift is likely.
