# System Architecture

## End-to-end workflow

```mermaid
flowchart TD
    A["PhysioNet/CinC 2019 CSV<br/>local, licensed research data"] --> B["Chunked validation<br/>ranges · units · duplicate keys"]
    B --> C["Patient-hour feature engineering<br/>past-only fill · missingness · physiology"]
    C --> D["Patient-level stratified split<br/>train / validation / test"]
    D --> E["Training-only preprocessing<br/>median imputation · train downsampling"]
    E --> F["LightGBM + Logistic Regression<br/>+ partial NEWS2-inspired comparator"]
    F --> G["Validation-only threshold selection<br/>official utility + specificity constraint"]
    G --> H["Frozen held-out evaluation<br/>PR-AUC · AUROC · calibration · utility"]
    H --> I["Patient-cluster uncertainty<br/>bootstrap · subgroup audit"]
    H --> J["SHAP patient-hour explanations<br/>top 3 drivers · global/case figures"]
    H --> K["Held-out prediction artifacts"]
    K --> L["PostgreSQL clinical warehouse<br/>normalized patients / stays / vitals / labs"]
    L --> M["Materialized BI views<br/>triage · organ flags · threshold burden"]
    J --> N["Streamlit retrospective research console"]
    M --> N
    I --> N
```

## Data and model boundaries

- **Raw data:** the authorized source CSV stays local and is never committed to the public repository.
- **Prediction boundary:** the classifier is trained on pre-onset rows. Patient IDs are grouping metadata; inferred onset and post-onset markers are evaluation metadata, never predictors.
- **Validation boundary:** Optuna tuning and alert-threshold selection use training and validation patients only. The test partition is held out for final evaluation.
- **Explanation boundary:** SHAP values describe how the fitted model arrived at a score; they are not causal or clinical explanations.
- **Analytics boundary:** PostgreSQL stores the de-identified cohort and retrospective held-out model scores for analysis. It is not a live clinical integration.
- **User interface:** Streamlit replays held-out ICU timelines and thresholds for education and portfolio demonstration. It is not connected to hospital systems.

## Main implementation modules

| Layer | Main files | Responsibility |
|---|---|---|
| Data validation | `src/sepsis_ews/cleaning.py` | Physiology ranges, FiO2 normalization, target construction |
| Features | `src/sepsis_ews/features.py` | Patient-local past-only features, missingness, oxygenation and organ proxies |
| Split | `src/sepsis_ews/splitting.py` | Patient-disjoint train/validation/test IDs |
| Evaluation | `src/sepsis_ews/evaluation.py` | Classification, threshold, alert burden, event lead time and bootstrap |
| Training | `scripts/train_and_score.py` | LightGBM and baseline comparisons; official full-timeline evaluator |
| Explainability | `scripts/explain_model.py` | Global SHAP, case studies and top patient-hour drivers |
| Warehouse | `sql/`, `scripts/load_postgres.py` | Staging and normalized clinical schema with BI views |
| Dashboard | `dashboard/app.py` | Retrospective ward census and patient bedside drill-down |

## Operational status

This is a reproducible research/portfolio prototype. Automated Python tests, compilation, Ruff undefined-name checks, shell syntax checks, and PostgreSQL 16 schema/load/materialized-view smoke integration run in GitHub Actions. The one-click Colab runner installs the project, loads the private dataset from Google Drive, checks package/data preflight, captures pipeline logs and creates a privacy-filtered output bundle. The complete data-dependent pipeline, local database ingestion and generated benchmark artifacts still require a successful runtime execution and review before release.
