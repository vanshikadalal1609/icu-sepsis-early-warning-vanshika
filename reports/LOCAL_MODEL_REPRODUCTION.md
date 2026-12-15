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

The classifier is trained only on pre-onset patient-hours. Full held-out patient timelines are retained for the official PhysioNet/CinC 2019 utility evaluator. The classifier is trained only on pre-onset patient-hours. Full held-out patient timelines are retained for the official PhysioNet/CinC 2019 utility evaluator. PR-AUC, AUROC and Brier score below are threshold-independent. Threshold-dependent clinical metrics and normalized utility are withheld until the exact vendored scorer is rerun end-to-end.

## Threshold-independent held-out ranking results

| Metric | Held-out result |
|---|---:|
| PR-AUC | **0.0747** |
| PR-AUC patient-bootstrap 95% CI | 0.0606–0.1013 |
| AUROC | **0.8437** |
| Brier score | 0.0114 |

## Baseline comparison — threshold-independent

| Model | PR-AUC | Patient-bootstrap 95% CI |
|---|---:|---:|
| LightGBM | **0.0747** | 0.0606–0.1013 |
| Logistic Regression | 0.0513 | 0.0425–0.0621 |
| Partial NEWS2-inspired proxy | 0.0244 | 0.0201–0.0325 |

The partial NEWS2-inspired comparator is not the validated NEWS2 instrument: consciousness/GCS is unavailable, and FiO2 is only an oxygen-support proxy. Its patient-hour coverage on the held-out pre-onset cohort was 96.7%.

LightGBM has the highest PR-AUC point estimate. Its 95% PR-AUC interval does not overlap the partial NEWS2 proxy interval, but overlaps the Logistic Regression interval; this does not establish a statistically clear separation from Logistic Regression.


## Sensitivity at fixed-specificity operating points (validation-selected specificity thresholds)

Thresholds below were selected on validation and evaluated on the held-out test patients.

| Operating point | Validation threshold | Test sensitivity | Test specificity | Test precision |
|---|---:|---:|---:|---:|
| 90% specificity | 0.03699 | 51.2% | 92.2% | 7.2% |
| 95% specificity | 0.06858 | 35.6% | 96.4% | 10.3% |

## Interpretation and limitations

The model demonstrates useful ranking signal over the partial NEWS2 proxy on this internal patient-level holdout. Threshold-dependent clinical metrics, alert burden and normalized utility are not quoted until the exact official scorer is rerun end-to-end. The current model is an untuned LightGBM baseline; Optuna trials, final pipeline-generated artifacts, calibration review, SQL execution against PostgreSQL and a fresh full end-to-end run remain outstanding.

This is a retrospective research result from a sampled public training cohort. There is no external hospital validation, prospective evaluation, clinician workflow study, or evidence supporting clinical use. Never use this model to diagnose, treat, trigger alarms, or prioritize real patients.
