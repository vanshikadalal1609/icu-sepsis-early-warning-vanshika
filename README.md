# ICU Sepsis Early-Warning Engine

**Patient-level machine learning · Explainable ICU time-series risk modelling · PostgreSQL analytics · Streamlit triage research console**

This repository contains a reproducible research prototype using the public PhysioNet/CinC Challenge 2019 hourly ICU training cohort. It estimates whether a patient's inferred sepsis onset falls within the next six hours. It is **not a medical device** and must never be used for diagnosis, treatment, alarm routing, or real-patient prioritization.

## Historical baseline results — pre-refactor

The uploaded CSV contains **1,552,210 hourly rows from 40,336 patients**; **2,932 patients** have at least one positive `SepsisLabel`. For a laptop-scale experiment, a seeded, stratified sample of 15,000 patients was split by patient into 10,500 train, 2,250 validation, and 2,250 test patients. Training-only negative downsampling was used. The latest pipeline selects the LightGBM operating threshold on validation by maximizing the official PhysioNet normalized utility subject to at least 90% specificity. It also reports separate 90% and 95% specificity operating points. The historical table below predates the current full-timeline utility pipeline.

| Held-out metric | Result |
|---|---:|
| PR-AUC | **0.0762** |
| ROC-AUC | **0.8431** |
| Sensitivity | **51.0%** |
| Specificity | **92.6%** |
| Precision | **7.5%** |
| Brier score | **0.0113** |
| Alert episode starts / 100 patient-days | **35.3** |

These are measured results from the previously completed baseline run, not targets. After the current temporal-feature and gap-aware alert-burden corrections, rerun the training command and replace these baseline figures with the newly generated `artifacts/metrics.json` values before presenting the project as a final model benchmark. The low precision and high alert burden are significant limitations. Performance is internal to a patient-level holdout from the public training cohort; no external-hospital evaluation was performed.

## Target definition and leakage controls

PhysioNet `SepsisLabel=1` begins six hours before the annotated onset. We infer onset as the first positive-label hour plus six. A row is positive when inferred onset is after the current hour and no more than six hours ahead. The classifier is fitted and ordinary early-warning metrics are calculated on pre-onset rows only. Complete validation and test timelines, including at/after-onset hours, are retained separately and scored with the official PhysioNet/CinC 2019 evaluator for normalized utility. This six-hour classifier target is not identical to the original challenge label, but the official utility is applied to full patient timelines.

Patients are split before model fitting. Forward fill is within patient only, limited to six rows, and never backfills. Missingness indicators are created before imputation. SpO2/FiO2 and SaO2/FiO2 oxygenation proxies, shock index, pulse pressure, partial qSOFA/SIRS proxies, organ-system flags, six-hour rolling means/standard deviations, and lactate clearance are engineered; no PaO2/PF ratio is constructed. Six-hour deltas are emitted only when the comparison row is exactly six elapsed hours earlier (not merely six records earlier). Alert episodes restart after a gap in hourly observations; monitored patient-days use observed patient-hours. The median imputer is fitted on train only. Validation and test rows are not downsampled. The inferred onset hour is retained only as evaluation metadata and explicitly excluded from the predictor matrix. Patient-level detection rate, median lead time/IQR, and never-septic false-alert episode share are calculated on held-out patients. Patient-cluster bootstrap 95% confidence intervals are reported for PR-AUC and official normalized utility. `Patient_ID` and `Hour` are metadata, never predictors.

## Repository map

- `src/sepsis_ews/` — reusable validation, feature, split, model, evaluation, and explanation modules.
- `scripts/train_and_score.py` — seeded cohort sampling, model comparisons and full-timeline official evaluation.
- `scripts/tune_model.py` — Optuna tuning with StratifiedGroupKFold on training patients only.
- `scripts/run_eda.py` — PRD biomedical EDA figures F1–F6 (200 dpi).
- `scripts/build_prd_figures.py` — held-out ROC/PR, calibration, threshold and lead-time figures F7–F10.
- `scripts/explain_model.py` — top-three patient-hour drivers and global/case-study SHAP figures F11–F12.
- `scripts/bias_audit.py` — age, gender and ICU-unit subgroup AUROC/sensitivity with patient-bootstrap CIs; generates F13.
- `scripts/bias_audit.py` — descriptive age, gender and ICU-unit-flag subgroup audit.
- `scripts/load_postgres.py` — chunked source CSV loader and normalized PostgreSQL warehouse reconciliation.
- `scripts/load_predictions_postgres.py` — chunked held-out prediction loader into the clinical risk table.
- `scripts/vendor/evaluate_sepsis_score.py` — official [PhysioNet/CinC 2019 evaluator](https://github.com/physionetchallenges/evaluation-2019), retained under BSD-2-Clause.
- `dashboard/app.py` — Streamlit retrospective ward census, triage board, organ-system flags, threshold replay and patient bedside drill-down.
- `sql/` — PostgreSQL staging/normalized clinical schemas, transactional load, seven clinical queries, materialized views and refresh script.
- `docs/MODEL_CARD.md` and `docs/TECHNICAL_NOTES.md` — use restrictions, methodology, limitations.
- `reports/` — EDA summary and subgroup audit artifacts.

## PostgreSQL warehouse

The loader streams the source CSV in chunks; it does not load the full file into memory.

```bash
createdb icu_warehouse
export DATABASE_URL="postgresql://YOUR_USER:YOUR_PASSWORD@localhost:5432/icu_warehouse"
python scripts/load_postgres.py --data data/raw/Dataset.csv --chunk-size 100000
# After model training, load held-out predictions for SQL analytics:
python scripts/load_predictions_postgres.py --predictions artifacts/test_predictions.csv
psql "$DATABASE_URL" -f sql/03_analytics_views.sql
psql "$DATABASE_URL" -f sql/04_refresh_views.sql
```

It creates the staging and normalized schemas, truncates only the staging table before reload, copies validated chunks, populates `clinical.patients`, `clinical.icu_stays`, `clinical.hourly_vitals` and `clinical.hourly_labs`, then checks staging-to-clinical row reconciliation. Keep database credentials out of GitHub.

## Run on macOS / VS Code

```bash
git clone https://github.com/vanshikadalal1609/icu-sepsis-early-warning-vanshika.git
cd icu-sepsis-early-warning-vanshika
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Place the authorized combined training CSV at `data/raw/Dataset.csv` (the dataset is deliberately not committed).

```bash
# Optional: tune LightGBM with Optuna and patient-grouped CV before final training
RUN_TUNING=1 OPTUNA_TRIALS=20 bash scripts/run_pipeline.sh

# Recommended default pipeline (uses tuned params if artifacts/best_params.json exists)
bash scripts/run_pipeline.sh

# Or run individual stages:
python scripts/train_and_score.py --data data/raw/Dataset.csv --output artifacts --patients 15000
# Optional faster run without the logistic-regression benchmark:
python scripts/train_and_score.py --data data/raw/Dataset.csv --output artifacts --patients 15000 --skip-logistic
python scripts/run_eda.py --data data/raw/Dataset.csv
python scripts/bias_audit.py --data data/raw/Dataset.csv
python scripts/explain_model.py --data data/raw/Dataset.csv --artifacts artifacts
streamlit run dashboard/app.py
pytest -q
```

For final confidence intervals, use `BOOTSTRAP_REPS=1000 bash scripts/run_pipeline.sh` after tuning. Subgroup intervals use `--bootstrap-reps 200` by default; increase this for final reporting if runtime permits. For larger cohorts, raise `--patients` only after checking available memory. The default cohort is a reproducible laptop-friendly sample, not the full 40,336-patient cohort.

## PostgreSQL

Run `sql/01_schema.sql`, load approved de-identified data into the staging table and model scores into `analytics.patient_hour_risk`, then run `sql/02_clinical_queries.sql` and `sql/03_analytics_views.sql`. See technical notes before loading any source data into a shared database.

## Research and data attribution

Contains information from the [PhysioNet/Computing in Cardiology Challenge 2019 dataset](https://physionet.org/content/challenge-2019/1.0.0/), made available under the Open Database License (ODbL) according to the license file supplied with this dataset. See `LICENSE-DATA.txt` for the supplied license text and obligations.

Primary reference: Reyna et al., *Early Prediction of Sepsis from Clinical Data: the PhysioNet/Computing in Cardiology Challenge 2019* (2019). The paper describes the hourly cohort, Sepsis-3 label construction, and clinical-utility scoring that rewards timely predictions and penalizes false alarms. This project uses the public training data and cannot evaluate the sequestered third-hospital cohort.

Data licensing and notices are retained separately in `LICENSE-DATA.txt`; the supplied ODbL text is preserved there, while the source CSV itself is excluded from Git. Original project code currently has no open-source license selected; see `LICENSE-CODE.txt` before reuse. Do not assume the code license applies to the dataset or vice versa. Respect ODbL attribution, share-alike, and derivative-database obligations where applicable.

## Safety and limitations

Retrospective/de-identified; sampled training cohort; no external-site or prospective validation; low precision and high alarm burden; missingness may encode workflow; no EHR integration, clinician workflow assessment, regulatory review, or clinical deployment. The model is for education and research only.
