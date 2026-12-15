# Fresh local model reproduction — 15,000-patient cohort

**Run status:** fresh local reproduction of the current repository's seeded cohort sampling, feature engineering, patient-level split, default LightGBM settings and validation-only threshold-selection protocol, using the supplied `Dataset.csv`. The repository's full end-to-end script and Optuna tuning still need a final run before this is treated as the release benchmark.

## Cohort and training setup

| Item | Value |
|---|---:|
| Seeded patient sample | 15,000 |
| Train / validation / test patients | 10,500 / 2,250 / 2,250 |
| Training rows used after negative downsampling | 250,000 |
| Positive training target rows | 4,578 |
| Held-out pre-onset patient-hours | 83,819 |
| Held-out full-timeline patient-hours | 84,396 |
| Held-out six-hour target prevalence | 1.167% |
| Engineered predictors | 125 |
| LightGBM best iteration | 252 |
| Bootstrap replicates | 200 patient-cluster resamples |

The classifier is trained only on pre-onset patient-hours. Full held-out patient timelines are retained for the official PhysioNet/CinC 2019 utility evaluator. The operating threshold is selected from a 0.05–0.95 validation grid by maximizing normalized utility subject to at least 90% validation specificity.

## Recommended LightGBM operating point

| Metric | Held-out result |
|---|---:|
| Validation-selected threshold | 0.05 |
| PR-AUC | **0.0747** |
| PR-AUC patient-bootstrap 95% CI | 0.0606–0.1013 |
| AUROC | **0.8437** |
| Sensitivity | **44.3%** |
| Specificity | **94.6%** |
| Precision | **8.8%** |
| Brier score | 0.0114 |
| Official normalized utility | Pending official-score reconciliation |
| Official utility patient-bootstrap 95% CI | Pending official-score reconciliation |

### Clinical operating characteristics

- Six-hour-window detection: **99 / 163 septic patients (60.7%)**.
- Median lead time among six-hour-window detections: **6.0 hours** (IQR **5.0–6.0**, n=99).
- Alert episode starts: **990**.
- Alert episodes per 100 full monitored patient-days: **28.2**.
- Alert episodes in never-septic patients: **61.7%**.

Only pre-onset hours can start an early-warning alert. The patient-day denominator includes the complete observed ICU stay. This prevents post-onset alerts from inflating early-warning episode counts while preserving the full monitored exposure.

## Baseline comparison

| Model | PR-AUC | PR-AUC 95% CI | Official normalized utility | Utility 95% CI |
|---|---:|---:|---:|---:|
| LightGBM | **0.0747** | 0.0606–0.1013 | **0.3775** | 0.3252–0.4404 |
| Logistic Regression | 0.0513 | 0.0425–0.0621 | 0.3200 | 0.2629–0.3793 |
| Partial NEWS2-inspired proxy | 0.0244 | 0.0201–0.0325 | 0.1109 | 0.0682–0.1533 |

The partial NEWS2-inspired comparator is not the validated NEWS2 instrument: consciousness/GCS is unavailable, and FiO2 is only an oxygen-support proxy. Its patient-hour coverage on the held-out pre-onset cohort was 96.7%.

The LightGBM point estimates exceed both baselines. Its 95% intervals do not overlap the partial NEWS2 proxy intervals for either PR-AUC or PhysioNet normalized utility. The LightGBM and Logistic Regression intervals overlap, so the evidence does not establish a statistically clear separation between those two models.

## Sensitivity at fixed-specificity operating points

Thresholds below were selected on validation and evaluated on the held-out test patients.

| Operating point | Validation threshold | Test sensitivity | Test specificity | Test precision |
|---|---:|---:|---:|---:|
| 90% specificity | 0.03699 | 51.2% | 92.2% | 7.2% |
| 95% specificity | 0.06858 | 35.6% | 96.4% | 10.3% |

## Interpretation and limitations

The model demonstrates useful ranking signal over the partial NEWS2 proxy on this internal patient-level holdout, but the low precision and high share of alert episodes in never-septic patients remain substantial alarm-burden problems. Normalized utility is not quoted until the official scorer reconciliation is complete. The current model is an untuned LightGBM baseline; Optuna trials, final pipeline-generated artifacts, calibration review, SQL execution against PostgreSQL and a fresh full end-to-end run remain outstanding.

This is a retrospective research result from a sampled public training cohort. There is no external hospital validation, prospective evaluation, clinician workflow study, or evidence supporting clinical use. Never use this model to diagnose, treat, trigger alarms, or prioritize real patients.
