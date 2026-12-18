# Development Sprint Status

Last updated: 18 December 2026

## Current state

The public repository contains the reproducible project structure, data-quality notes, a patient-level LightGBM training pipeline, model comparison baselines, SQL analytics, a retrospective Streamlit research console, tests, and safety documentation.

The source CSV is deliberately excluded from GitHub. Place the authorized file at `data/raw/Dataset.csv` locally.

## Work completed in this sprint

- Verified the supplied dataset: 1,552,210 hourly rows, 40,336 patients, 2,932 patients with positive sepsis labels, no duplicate patient-hour keys, and no nonconsecutive hour gaps in this file.
- Hardened target construction and FiO2 normalization/outlier handling.
- Made six-hour deltas depend on exactly six elapsed hours rather than six rows.
- Kept patient-local forward fill and train-only median imputation; retained all-empty feature columns to keep model feature dimensions stable.
- Added gap-aware alert episode counts and observed patient-hour exposure.
- Added scaled, class-weighted Logistic Regression and a clearly labelled partial NEWS2-inspired comparator. The latter is not validated NEWS2: GCS/consciousness is unavailable and FiO2 is only an oxygen-support proxy.
- Added the official PhysioNet/CinC 2019 evaluator under its BSD-2-Clause license; full timelines are retained for official normalized utility while post-onset rows are excluded from classifier fitting and ordinary early-warning metrics.
- Selected the recommended LightGBM threshold on validation by maximizing official normalized utility subject to at least 90% specificity; added 90% and 95% specificity test operating points.
- Added patient-level detection both by onset and inside the six-hour prediction window, six-hour lead-time median/IQR, never-septic episode share, and patient-cluster bootstrap confidence intervals for PR-AUC and official normalized utility across the model and baselines.
- Added optional Optuna hyperparameter tuning with StratifiedGroupKFold restricted to training patients, fold-local imputation and negative downsampling.
- Added chunked PostgreSQL staging loader, normalized clinical warehouse, held-out prediction loader and materialized BI views. Added a PostgreSQL 16 CI smoke fixture to execute schema creation, staging-to-clinical loading and all materialized BI views.
- Added held-out age, gender and MICU/SICU subgroup AUROC/sensitivity with patient-cluster 95% confidence intervals and F13 forest plot.
- Implemented all PRD EDA figures F1–F6, held-out evaluation figures F7–F10, SHAP global/case-study figures F11–F12, and subgroup performance figure F13 (generated locally by the pipeline).
- Rebuilt the Streamlit research console around alert-threshold and ICU-census-hour controls, full-ward triage, organ-system flags, patient bedside drill-down, dynamic alert burden, six-hour-window lead time and SHAP drivers.
- Expanded PostgreSQL schema to include all source measurements and made analytics views model-version aware.
- Preserved the supplied ODbL license text and clarified that the original code license has not yet been selected.
- Added one-command pipeline runner and CI checks for 18 Python tests, Python compilation, shell syntax and PostgreSQL warehouse/BI-view smoke integration.
- Follow-up dashboard review removed a stale undefined-variable reference from the ward summary; CI now runs Ruff's undefined-name check on the Streamlit app. Corrected the subgroup audit Markdown table to match all nine reported columns.
- Added a Streamlit AppTest smoke test that launches the dashboard against a synthetic held-out cohort; the complete GitHub Actions workflow passed, including pytest, compilation, Ruff undefined-name check, shell syntax and PostgreSQL 16 smoke integration.
- Added a fail-fast artifact validator for model bundle, metrics, held-out predictions, top-three SHAP drivers, subgroup audit and PRD figures F1–F13; wired it into the one-command pipeline so a run cannot print 'Pipeline complete' when required deliverables are missing.

## Colab and release-readiness follow-up — 18 December 2026

- Added a one-click Colab workflow that installs the editable package, mounts private Google Drive data, validates required dataset columns, verifies the `sepsis_ews` import, and runs the pipeline with a captured diagnostic log.
- Removed the legacy browser upload cell to avoid a second large-file upload prompt.
- Added a privacy-filtered submission ZIP that excludes the raw CSV and row-level prediction/explanation outputs.
- Updated README instructions and added `docs/REPRODUCTION_GUIDE.md` covering Colab/local execution, artifact gates, dashboard requirements, privacy and interpretation guardrails.
- GitHub Actions passed for the Colab import-path fix, Drive loader, removal of the obsolete upload cell, dependency/preflight/logging hardening, ZIP privacy exclusions and README updates.
- The full data-dependent Colab run remains in progress with the project owner. No new end-to-end model metrics are claimed until a complete successful run generates and validates `artifacts/metrics.json`.

## Important benchmark caveat

The README and model card now contain fresh local reproduction metrics from the supplied CSV using the current sampling, feature, split and default model settings. These results are recorded in `reports/LOCAL_MODEL_REPRODUCTION.md`; they are not yet the final artifacts from the full repository pipeline. Re-run `bash scripts/run_pipeline.sh` and reconcile `artifacts/metrics.json` before calling the release benchmark final.

## Next work session — priority order

1. Complete the current Colab run and reconcile its metrics against `reports/LOCAL_MODEL_REPRODUCTION.md`.
2. Resolve any runtime issues from full-data EDA, logistic baseline, partial NEWS2 proxy, bootstrap, subgroup audit, and SHAP explanation steps.
3. Review F1–F13 generated figures and inspect dashboard filters, census replay and top-driver joins using fresh artifacts.
4. Validate Optuna grouped-CV runtime and results only after the untuned pipeline succeeds.
5. Validate the full 1.5m-row PostgreSQL load and held-out prediction ingestion against a local PostgreSQL instance.
6. Review final aggregate metrics, model card, safety limits and internship handoff materials.

## Non-negotiable safety constraints

- No patient may cross train/validation/test splits.
- No future measurements, backfill, or cross-patient imputation.
- Threshold selection and model tuning must not use test outcomes.
- No real-patient clinical use, diagnosis, treatment, alert routing, or operational triage.
- Do not commit the source dataset or generated patient-level predictions to the public repository.
