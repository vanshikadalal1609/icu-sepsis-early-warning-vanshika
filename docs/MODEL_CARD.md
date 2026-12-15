# Model Card: ICU Sepsis Early-Warning Research Prototype

## Intended use
Educational and retrospective research only. This model is not a medical device and is not intended to diagnose sepsis, guide treatment, trigger clinical alarms, or prioritize real patients.

## Dataset
Public PhysioNet/CinC Challenge 2019 training data: hourly ICU vital signs, laboratory values, demographics, and SepsisLabel. Source CSV is not redistributed from this repository.

## Prediction target
The first positive SepsisLabel hour plus six hours is used as an estimate of annotated onset. The model estimates whether this onset occurs in the next six hours. Rows at or after inferred onset are excluded. This is not an exact reproduction of the official Challenge scoring procedure.

## Validation
Patient-level stratified train/validation/test split. No patient appears in more than one split. Imputation is learned on training data only. Threshold selection uses validation data only; held-out test is evaluated once.

## Baseline result
The documented experiment is a 15,000-patient cohort. Held-out PR-AUC 0.0762, ROC-AUC 0.8431, sensitivity 0.510, specificity 0.926, precision 0.075, Brier score 0.0113. Threshold was selected on validation to target 90% specificity. Approximate alert episode starts: 35.3 per 100 patient-days.

## Key limitations
Low precision, high alert burden, internal holdout only, no external hospital validation, no prospective evaluation, no clinician workflow or impact study. Missingness can encode hospital workflow and measurement practice. Dataset shift is likely. Demographic subgroup analyses are descriptive and underpowered for safety conclusions.
