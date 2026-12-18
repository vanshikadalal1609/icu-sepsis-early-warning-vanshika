# Reproduction and Release Checklist

## Purpose and scope

This guide describes how to reproduce the retrospective research pipeline and verify its outputs. The project is an educational research prototype, not a medical device. Never use its predictions for diagnosis, treatment, clinical alarms, or real-patient prioritization.

## Recommended route: Google Colab

1. Keep the authorized PhysioNet/CinC 2019 combined training CSV in a private Google Drive folder at `MyDrive/icu-sepsis-data/Dataset.csv`.
2. Open the [one-click Colab notebook](https://colab.research.google.com/github/vanshikadalal1609/icu-sepsis-early-warning-vanshika/blob/main/notebooks/ICU_Sepsis_Early_Warning_One_Click.ipynb).
3. Run every cell in order. The notebook clones the repository, installs the editable project and development dependencies, mounts Drive, copies the CSV into the temporary Colab runtime, and checks the required column names.
4. Confirm the package preflight prints `Package import OK` before the training pipeline begins.
5. Allow the pipeline to finish. The notebook captures the full console output in `pipeline_colab.log` and prints the final log section if a stage fails.
6. Review the generated `artifacts/metrics.json`. Only metrics from this fresh successful run should be used in the final report.
7. Download the privacy-filtered ZIP. The ZIP intentionally excludes the raw dataset and row-level patient predictions and explanation tables.

If the run fails, copy the first traceback and the final 30–50 lines from the pipeline output. Do not treat a later missing-`metrics.json` error as the root cause: it usually means an earlier pipeline stage failed.

## Local reproduction

Place the authorized CSV at `data/raw/Dataset.csv`, then run:

```bash
python -m pip install -e '.[dev]'
bash scripts/run_pipeline.sh
```

Optional tuning is separate and should be run only when there is sufficient runtime and memory:

```bash
RUN_TUNING=1 OPTUNA_TRIALS=10 TUNING_PATIENTS=5000 bash scripts/run_pipeline.sh
```

The default runner samples 15,000 patients, caps the training matrix, and uses 200 patient-cluster bootstrap replicates. These are development-friendly settings, not a full-cohort benchmark. For final uncertainty estimates, increase bootstrap replicates only after a successful baseline run and adequate compute capacity.

## Required output checks

The pipeline's final validator checks:

- `artifacts/metrics.json` contains test metrics, validation threshold protocol, six-hour clinical event metrics, official utility and both baseline reports.
- `artifacts/model.joblib` exists.
- Held-out predictions contain valid probabilities, binary targets, unique patient-hour keys and required evaluation metadata.
- Top-three SHAP driver output, global SHAP summary and case-study JSON exist.
- The subgroup audit JSON exists.
- PRD evidence figures F1–F13 exist.

The validator is a completeness and consistency gate. It does not prove external validity, clinical safety, calibration in another hospital, or suitability for patient care.

## Dashboard

After a successful run, launch the retrospective console from the repository root:

```bash
streamlit run dashboard/app.py
```

The dashboard reads `artifacts/test_predictions.csv`, `artifacts/metrics.json`, optional `artifacts/top_drivers.csv`, and figures under `reports/figures`. These row-level files are deliberately not included in the shareable ZIP. Keep them in the private runtime or local workspace. The dashboard is a research replay, not a live ward interface.

## Privacy and release hygiene

- Never commit the source CSV, row-level predictions, patient-hour explanations, database credentials, or private Drive files.
- Share aggregate metrics and plots only after reviewing them for accidental row-level disclosure.
- Keep database credentials in environment variables, not source files or notebooks.
- Preserve dataset attribution and ODbL obligations. The dataset license is separate from the original project-code license.
- The project currently has no selected open-source license for its original code; do not describe it as MIT-licensed or otherwise open-source licensed.

## Interpretation guardrails

- The classifier's target is the inferred onset window in the next six hours; this is not identical to the original PhysioNet challenge label.
- The NEWS2-inspired comparator is partial, not the validated NEWS2 instrument; GCS/consciousness is unavailable.
- SHAP values are model attributions, not causal or clinical explanations.
- Threshold selection and tuning must not use held-out test outcomes.
- Internal patient-level holdout performance is not external-hospital or prospective validation.
- Report low precision and alarm burden prominently; do not present sensitivity alone as evidence of readiness.
