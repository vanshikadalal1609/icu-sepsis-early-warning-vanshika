# Development Sprint Status

Last updated: 15 December 2026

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
- Added patient-cluster bootstrap confidence intervals for held-out LightGBM metrics.
- Added held-out age/gender subgroup performance summaries.
- Expanded EDA figures and dataset validation reporting.
- Improved the Streamlit research console with cohort metrics, model comparisons, uncertainty intervals, risk trajectories, and top-driver drill-down.
- Expanded PostgreSQL schema to include all source measurements and made analytics views model-version aware.
- Preserved the supplied ODbL license text and clarified that the original code license has not yet been selected.
- Added one-command pipeline runner and CI syntax compilation.

## Important benchmark caveat

The README and model card contain historical baseline metrics from an earlier code revision. They are explicitly marked as historical. Do not quote them as the latest model results until the updated pipeline has been run and the generated `artifacts/metrics.json` has been reviewed.

## Next work session — priority order

1. Run `bash scripts/run_pipeline.sh` with the supplied CSV and inspect the fresh metrics.
2. Resolve any runtime issues from the full-data EDA, logistic baseline, NEWS2 proxy, bootstrap, subgroup audit, and local explanation steps.
3. Replace historical baseline figures only with verified fresh metrics.
4. Add calibration analysis, clinical utility/lead-time evaluation, and alert episode review.
5. Expand EDA/dashboard coverage toward the PRD figure and ward-triage requirements.
6. Validate PostgreSQL loading instructions and all six SQL queries against a running PostgreSQL instance.
7. Review model card, safety limits, README, and final portfolio presentation.

## Non-negotiable safety constraints

- No patient may cross train/validation/test splits.
- No future measurements, backfill, or cross-patient imputation.
- Threshold selection and model tuning must not use test outcomes.
- No real-patient clinical use, diagnosis, treatment, alert routing, or operational triage.
- Do not commit the source dataset or generated patient-level predictions to the public repository.
