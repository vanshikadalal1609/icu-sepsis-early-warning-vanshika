# Generated Artifacts

Model outputs are generated locally by `scripts/train_and_score.py` and the complete runner `scripts/run_pipeline.sh`. They are intentionally excluded from version control.

## Expected outputs

- `metrics.json` — aggregate held-out metrics, validation threshold protocol, event/lead-time results, official utility and baseline comparisons.
- `model.joblib` — fitted LightGBM model and preprocessing metadata.
- `test_predictions.csv` — row-level held-out patient-hour predictions and evaluation metadata.
- `baseline_predictions.csv` — row-level comparator predictions.
- `top_drivers.csv` and `shap_case_studies.json` — patient-hour model attribution outputs.
- `shap_global.csv` and `feature_importance.csv` — aggregate feature-attribution and importance tables.

## Privacy

Treat this directory as private research data. Do not commit the source CSV, row-level predictions, patient-hour SHAP explanations, model binaries, or database extracts to a public repository. The Colab submission ZIP intentionally excludes raw and row-level prediction/explanation tables. The dashboard requires local `test_predictions.csv` and optionally `top_drivers.csv`; keep these files in the private runtime or local workspace.

The artifact validator checks required files and structural consistency. It does not establish clinical validity, external-hospital generalization, or fitness for clinical use.
