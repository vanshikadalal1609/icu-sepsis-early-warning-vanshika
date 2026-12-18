# ICU Sepsis Early-Warning Engine

**Patient-level machine learning · Explainable ICU time-series risk modelling · PostgreSQL analytics · Streamlit triage research console**

This repository contains a reproducible research prototype using the public PhysioNet/CinC Challenge 2019 hourly ICU training cohort. It estimates whether a patient's inferred sepsis onset falls within the next six hours. It is **not a medical device** and must never be used for diagnosis, treatment, alarm routing, or real-patient prioritization.

## Fresh local model reproduction — default untuned LightGBM

A fresh local reproduction was run on the uploaded CSV using the repository's seeded 15,000-patient sample, patient-level 10,500 / 2,250 / 2,250 split, 250,000-row training cap, 125 engineered predictors and default LightGBM settings (early stopping at iteration 252). The full reproduction is documented in [LOCAL_MODEL_REPRODUCTION.md](reports/LOCAL_MODEL_REPRODUCTION.md).

| Threshold-independent held-out metric | Result |
|---|---:|
| PR-AUC | **0.0747** |
| Patient-bootstrap PR-AUC 95% CI | 0.0606–0.1013 |
| ROC-AUC | **0.8437** |
| Brier score | **0.0114** |

| Baseline PR-AUC comparison | PR-AUC | Patient-bootstrap 95% CI |
|---|---:|---:|
| LightGBM | **0.0747** | 0.0606–0.1013 |
| Logistic Regression | 0.0513 | 0.0425–0.0621 |
| Partial NEWS2-inspired proxy | 0.0244 | 0.0201–0.0325 |

LightGBM has the highest PR-AUC point estimate. Its 95% PR-AUC interval does not overlap the partial NEWS2 proxy interval, but overlaps the Logistic Regression interval. The partial NEWS2-inspired score is not the validated NEWS2 instrument.

**Threshold-dependent metrics and normalized utility are pending an exact end-to-end rerun against the vendored official PhysioNet evaluator.** The committed pipeline selects thresholds on validation only; do not quote a recommended threshold, sensitivity, precision, lead time or alert burden from this local reproduction until `artifacts/metrics.json` has been regenerated and reviewed.

**Reproduction caveat:** this is a fresh local reproduction of the committed sampling, feature, split and model settings, not yet the final output of the repository's complete end-to-end runner. Run `bash scripts/run_pipeline.sh` to regenerate the official artifacts, figures and final benchmark. This remains a research-only result on an internal holdout; no external-hospital or prospective evaluation has been performed.

## Target definition and leakage controls

PhysioNet `SepsisLabel=1` begins six hours before the annotated onset. We infer onset as the first positive-label hour plus six. A row is positive when inferred onset is after the current hour and no more than six hours ahead. The classifier is fitted and ordinary early-warning metrics are calculated on pre-onset rows only. Complete validation and test timelines, including at/after-onset hours, are retained separately and scored with the official PhysioNet/CinC 2019 evaluator for normalized utility. This six-hour classifier target is not identical to the original challenge label, but the official utility is applied to full patient timelines.

Patients are split before model fitting. Forward fill is within patient only, limited to six rows, and never backfills. Missingness indicators are created before imputation. SpO2/FiO2 and SaO2/FiO2 oxygenation proxies, shock index, pulse pressure, partial qSOFA/SIRS proxies, organ-system flags, six-hour rolling means/standard deviations, and lactate clearance are engineered; no PaO2/PF ratio is constructed. Six-hour deltas are emitted only when the comparison row is exactly six elapsed hours earlier (not merely six records earlier). Alert episodes restart after a gap in hourly observations. Only pre-onset alerts count as early-warning episodes, while the patient-day denominator includes the complete observed ICU stay. The median imputer is fitted on train only. Validation and test rows are not downsampled. The inferred onset hour is retained only as evaluation metadata and explicitly excluded from the predictor matrix. Patient-level detection rate, median lead time/IQR, and never-septic false-alert episode share are calculated on held-out patients. Patient-cluster bootstrap 95% confidence intervals are reported for PR-AUC and official normalized utility. `Patient_ID` and `Hour` are metadata, never predictors.

## Architecture and reproduction

See [the end-to-end system architecture](docs/ARCHITECTURE.md) for the data flow, validation boundaries, model components, warehouse and dashboard design. Follow the [reproduction and release checklist](docs/REPRODUCTION_GUIDE.md) for Colab/local setup, artifact validation, dashboard launch, privacy and reporting guardrails.

## Repository map

- `src/sepsis_ews/` — reusable validation, feature, split, model, evaluation, and explanation modules.
- `scripts/train_and_score.py` — seeded cohort sampling, model comparisons and full-timeline official evaluation.
- `scripts/tune_model.py` — Optuna tuning with StratifiedGroupKFold on training patients only.
- `scripts/run_eda.py` — PRD biomedical EDA figures F1–F6 (200 dpi).
- `scripts/build_prd_figures.py` — held-out ROC/PR, calibration, threshold and lead-time figures F7–F10.
- `scripts/explain_model.py` — top-three patient-hour drivers and global/case-study SHAP figures F11–F12.
- `scripts/bias_audit.py` — age, gender and MICU/SICU subgroup AUROC/sensitivity with patient-bootstrap CIs; generates F13.
- `scripts/load_postgres.py` — chunked source CSV loader and normalized PostgreSQL warehouse reconciliation.
- `scripts/load_predictions_postgres.py` — chunked held-out prediction loader into the clinical risk table.
- `scripts/vendor/evaluate_sepsis_score.py` — official [PhysioNet/CinC 2019 evaluator](https://github.com/physionetchallenges/evaluation-2019), retained under BSD-2-Clause.
- `dashboard/app.py` — Streamlit retrospective ward census, triage board, organ-system flags, threshold replay and patient bedside drill-down.
- `sql/` — PostgreSQL staging/normalized clinical schemas, transactional load, seven clinical queries, materialized views and refresh script.
- `docs/MODEL_CARD.md` and `docs/TECHNICAL_NOTES.md` — use restrictions, methodology, limitations.
- `reports/` — EDA summary, subgroup audit and [fresh local model reproduction](reports/LOCAL_MODEL_REPRODUCTION.md).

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

## Run in Google Colab

If local Python setup is difficult, use the [one-click Google Colab notebook](https://colab.research.google.com/github/vanshikadalal1609/icu-sepsis-early-warning-vanshika/blob/main/notebooks/ICU_Sepsis_Early_Warning_One_Click.ipynb). Before running it, upload the authorized combined training CSV to your **private Google Drive** at `MyDrive/icu-sepsis-data/Dataset.csv` (create the `icu-sepsis-data` folder if needed). Open the notebook, choose a runtime, then run the cells in order. The notebook installs the project and its declared dependencies, mounts Drive, copies the CSV into the Colab workspace, checks the required dataset columns and `sepsis_ews` package import, runs the default 15,000-patient pipeline, saves a diagnostic log, validates the generated artifacts, and downloads a ZIP of reports and model outputs. The ZIP excludes the raw dataset and patient-level prediction/explanation tables. Keep raw data and patient-level predictions private; do not commit them to GitHub. Runtime availability and memory depend on your Colab account; if the session runs out of memory, use a high-RAM runtime or reduce the patient sample.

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
RUN_TUNING=1 OPTUNA_TRIALS=10 TUNING_PATIENTS=5000 bash scripts/run_pipeline.sh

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

## Research and data attribution

Contains information from the [PhysioNet/Computing in Cardiology Challenge 2019 dataset](https://physionet.org/content/challenge-2019/1.0.0/), made available under the Open Database License (ODbL) according to the license file supplied with this dataset. See `LICENSE-DATA.txt` for the supplied license text and obligations.

Primary reference: Reyna et al., *Early Prediction of Sepsis from Clinical Data: the PhysioNet/Computing in Cardiology Challenge 2019* (2019). The paper describes the hourly cohort, Sepsis-3 label construction, and clinical-utility scoring that rewards timely predictions and penalizes false alarms. This project uses the public training data and cannot evaluate the sequestered third-hospital cohort.

Data licensing and notices are retained separately in `LICENSE-DATA.txt`; the supplied ODbL text is preserved there, while the source CSV itself is excluded from Git. Original project code currently has no open-source license selected; see `LICENSE-CODE.txt` before reuse. Do not assume the code license applies to the dataset or vice versa. Respect ODbL attribution, share-alike, and derivative-database obligations where applicable.

## Safety and limitations

Retrospective/de-identified; sampled training cohort; no external-site or prospective validation; low precision and high alarm burden; missingness may encode workflow; no EHR integration, clinician workflow assessment, regulatory review, or clinical deployment. The model is for education and research only.
