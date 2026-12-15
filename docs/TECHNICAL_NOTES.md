# Technical Notes

## Data pipeline
1. Validate patient ID, hour, binary outcome, duplicate patient-hour keys, and FiO2 representation.
2. Infer onset from first positive SepsisLabel hour + six hours.
3. Define a forward six-hour onset window and remove post-onset hours.
4. Create missingness indicators before patient-local forward fill (maximum six hours); no backward fill.
5. Add SpO2/FiO2 and SaO2/FiO2 oxygenation proxies (FiO2 is normalized to a fraction; no PaO2/PF ratio is constructed), shock index, pulse pressure, partial qSOFA/SIRS proxies, organ-system flags, six-hour rolling means/standard deviations, lactate clearance and six-hour changes. Rolling windows and deltas are suppressed when the expected hourly timeline is discontinuous.
6. Split at patient level, fit median imputation on training only, and train LightGBM.
7. Compare a scaled Logistic Regression baseline and a partial NEWS2-inspired score with thresholds selected on validation only; the latter omits consciousness/GCS and uses FiO2 as an imperfect oxygen-support proxy.
8. Keep inferred onset hour and post-onset flags as evaluation-only metadata, never predictors. Fit and evaluate ordinary hour-level classifier metrics on pre-onset rows only; score complete timelines with the official PhysioNet evaluator for normalized utility. Report patient-level detection rate, lead time/IQR, and never-septic false-alert share.
9. Choose the LightGBM alert threshold on validation only; report held-out metrics with patient-cluster bootstrap confidence intervals, patient-hour alert burden, and alert episode starts (a missing-hour gap resets an episode).

## Resource profile
Default run samples 15,000 patients and caps the training matrix. Increase cohort size only after assessing RAM. For a full cohort run, memory optimization and chunked feature materialization to Parquet are recommended.

## Interpretation
Global feature importance is available in artifacts/feature_importance.csv. The model is tree-based and predictions are not causal explanations. Patient-hour SHAP contributions are computed from the fitted LightGBM model. F11 summarizes global held-out contributions; F12 shows cumulative contribution waterfalls for representative true-alert, false-alarm and missed-case patient-hours when those case types exist. The top three drivers are exported for every held-out early-warning alert and sampled background hours. These are model attributions, not causal explanations.

## Data leakage checklist
- Patient IDs are used only for grouping/splitting, never as features.
- Hour is used to sort and infer event timing, not as a feature in the default model.
- No backward fill, cross-patient imputation, or post-onset rows.
- Threshold chosen without test data.
- Alert episode counts reset across nonconsecutive observation hours; exposure is observed patient-hours divided by 24.
- The subgroup audit evaluates held-out age, gender and MICU/SICU performance descriptively with patient-cluster confidence intervals; it is not proof of fairness or clinical safety.
- Never use test metrics to tune features or hyperparameters.
