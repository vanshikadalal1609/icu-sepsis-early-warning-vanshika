"""Fail-fast checks for the artifacts required by the retrospective project demo."""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd


REQUIRED_FIGURES = [
    "F1_class_imbalance.png",
    "F2_pre_onset_trajectories.png",
    "F3_lab_missingness_heatmap.png",
    "F4_physiological_correlation.png",
    "F5_temporal_onset_distribution.png",
    "F6_artifact_report.png",
    "F7_roc_precision_recall.png",
    "F8_reliability_calibration.png",
    "F9_threshold_tradeoff.png",
    "F10_lead_time_distribution.png",
    "F11_shap_global.png",
    "F12_shap_patient_cases.png",
    "F13_subgroup_performance.png",
]


def validate(artifacts: Path, figures: Path) -> list[str]:
    errors = []
    required = [
        artifacts / "metrics.json",
        artifacts / "model.joblib",
        artifacts / "test_predictions.csv",
        artifacts / "baseline_predictions.csv",
        artifacts / "top_drivers.csv",
        artifacts / "shap_global.csv",
        artifacts / "shap_case_studies.json",
        artifacts / "../reports/subgroup_audit.json",
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty required artifact: {path}")

    metrics_path = artifacts / "metrics.json"
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text())
            for key in ["test", "threshold_protocol", "test_clinical_event_metrics",
                        "official_test_metrics", "logistic_regression_baseline",
                        "news2_proxy_baseline"]:
                if key not in metrics:
                    errors.append(f"metrics.json is missing required section: {key}")
            threshold = metrics.get("threshold_protocol", {}).get("selected_threshold")
            if threshold is None or not 0 < float(threshold) < 1:
                errors.append("metrics.json has no valid validation-selected threshold")
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
            errors.append(f"Could not parse metrics.json: {exc}")

    predictions_path = artifacts / "test_predictions.csv"
    if predictions_path.is_file():
        try:
            predictions = pd.read_csv(predictions_path, nrows=5)
            columns = {"Patient_ID", "Hour", "risk_probability", "alert_threshold",
                       "target", "onset_hour", "post_onset"}
            missing = sorted(columns - set(predictions.columns))
            if missing:
                errors.append(f"test_predictions.csv missing columns: {missing}")
        except (OSError, pd.errors.ParserError) as exc:
            errors.append(f"Could not read test_predictions.csv: {exc}")

    drivers_path = artifacts / "top_drivers.csv"
    if drivers_path.is_file():
        try:
            drivers = pd.read_csv(drivers_path, nrows=5)
            expected = {"Patient_ID", "Hour", "driver_1", "driver_2", "driver_3"}
            missing = sorted(expected - set(drivers.columns))
            if missing:
                errors.append(f"top_drivers.csv missing columns: {missing}")
        except (OSError, pd.errors.ParserError) as exc:
            errors.append(f"Could not read top_drivers.csv: {exc}")

    for filename in REQUIRED_FIGURES:
        path = figures / filename
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty PRD figure: {path}")
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--figures", default="reports/figures")
    args = parser.parse_args()
    errors = validate(Path(args.artifacts), Path(args.figures))
    if errors:
        print("Artifact validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        raise SystemExit(1)
    print("Artifact validation passed: model, metrics, predictions, SHAP, subgroup report and F1-F13 figures are present.")


if __name__ == "__main__":
    main()
