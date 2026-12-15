"""Fail-fast checks for required, internally consistent research-demo artifacts."""
from pathlib import Path
import argparse
import json
import sys
import sqlite3
import tempfile

import numpy as np
import pandas as pd


REQUIRED_FIGURES = [
    "F1_class_imbalance.png", "F2_pre_onset_trajectories.png",
    "F3_lab_missingness_heatmap.png", "F4_physiological_correlation.png",
    "F5_temporal_onset_distribution.png", "F6_artifact_report.png",
    "F7_roc_precision_recall.png", "F8_reliability_calibration.png",
    "F9_threshold_tradeoff.png", "F10_lead_time_distribution.png",
    "F11_shap_global.png", "F12_shap_patient_cases.png",
    "F13_subgroup_performance.png",
]


def _validate_json(path: Path, errors: list[str]) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        return
    try:
        json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        errors.append(f"Could not parse {path.name}: {exc}")


def _contains_duplicate_patient_hours(path: Path) -> bool:
    """Check patient-hour uniqueness with a disk-backed index to bound RAM use."""
    with tempfile.TemporaryDirectory(prefix="sepsis_artifact_check_") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "keys.sqlite")
        try:
            connection.execute(
                "CREATE TABLE keys (patient_id TEXT NOT NULL, hour TEXT NOT NULL, "
                "PRIMARY KEY (patient_id, hour))"
            )
            for chunk in pd.read_csv(
                path, usecols=["Patient_ID", "Hour"], chunksize=100000
            ):
                if chunk.isna().any().any():
                    return True
                rows = [
                    (str(patient_id), str(hour))
                    for patient_id, hour in chunk.itertuples(index=False, name=None)
                ]
                before = connection.total_changes
                connection.executemany(
                    "INSERT OR IGNORE INTO keys VALUES (?, ?)", rows
                )
                if connection.total_changes - before != len(rows):
                    return True
            return False
        finally:
            connection.close()


def validate(artifacts: Path, figures: Path) -> list[str]:
    errors = []
    required = [
        artifacts / "metrics.json", artifacts / "model.joblib",
        artifacts / "test_predictions.csv", artifacts / "baseline_predictions.csv",
        artifacts / "top_drivers.csv", artifacts / "shap_global.csv",
        artifacts / "shap_case_studies.json", artifacts / "../reports/subgroup_audit.json",
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty required artifact: {path}")

    metrics_path = artifacts / "metrics.json"
    if metrics_path.is_file() and metrics_path.stat().st_size:
        try:
            metrics = json.loads(metrics_path.read_text())
            required_sections = [
                "test", "threshold_protocol", "test_clinical_event_metrics",
                "official_test_metrics", "logistic_regression_baseline", "news2_proxy_baseline",
            ]
            for key in required_sections:
                if key not in metrics:
                    errors.append(f"metrics.json is missing required section: {key}")
            threshold = metrics.get("threshold_protocol", {}).get("selected_threshold")
            if threshold is None or not np.isfinite(float(threshold)) or not 0 < float(threshold) < 1:
                errors.append("metrics.json has no valid validation-selected threshold")
        except (json.JSONDecodeError, OSError, TypeError, ValueError, AttributeError) as exc:
            errors.append(f"Could not parse or validate metrics.json: {exc}")

    predictions_path = artifacts / "test_predictions.csv"
    if predictions_path.is_file() and predictions_path.stat().st_size:
        required_columns = {
            "Patient_ID", "Hour", "risk_probability", "alert_threshold",
            "target", "onset_hour", "post_onset",
        }
        try:
            header = set(pd.read_csv(predictions_path, nrows=0).columns)
            missing = sorted(required_columns - header)
            if missing:
                errors.append(f"test_predictions.csv missing columns: {missing}")
            else:
                row_count = 0
                for chunk in pd.read_csv(predictions_path, usecols=list(required_columns), chunksize=100000):
                    row_count += len(chunk)
                    probabilities = pd.to_numeric(chunk["risk_probability"], errors="coerce")
                    thresholds = pd.to_numeric(chunk["alert_threshold"], errors="coerce")
                    targets = pd.to_numeric(chunk["target"], errors="coerce")
                    if probabilities.isna().any() or not np.isfinite(probabilities).all() or not probabilities.between(0, 1).all():
                        errors.append("test_predictions.csv contains missing, non-finite or out-of-range risk probabilities")
                        break
                    if thresholds.isna().any() or not np.isfinite(thresholds).all() or not thresholds.between(0, 1).all():
                        errors.append("test_predictions.csv contains invalid alert thresholds")
                        break
                    if targets.isna().any() or not targets.isin([0, 1]).all():
                        errors.append("test_predictions.csv target must contain only 0/1 values")
                        break
                if row_count == 0:
                    errors.append("test_predictions.csv contains no prediction rows")
                elif {"Patient_ID", "Hour"}.issubset(header):
                    if _contains_duplicate_patient_hours(predictions_path):
                        errors.append(
                            "test_predictions.csv contains missing or duplicate patient-hour keys"
                        )
        except (OSError, pd.errors.ParserError, ValueError) as exc:
            errors.append(f"Could not read or validate test_predictions.csv: {exc}")

    drivers_path = artifacts / "top_drivers.csv"
    if drivers_path.is_file() and drivers_path.stat().st_size:
        try:
            drivers = pd.read_csv(drivers_path, nrows=5)
            expected = {"Patient_ID", "Hour", "driver_1", "driver_2", "driver_3"}
            missing = sorted(expected - set(drivers.columns))
            if missing:
                errors.append(f"top_drivers.csv missing columns: {missing}")
            elif drivers.empty:
                errors.append("top_drivers.csv contains no explanation rows")
        except (OSError, pd.errors.ParserError) as exc:
            errors.append(f"Could not read top_drivers.csv: {exc}")

    for name in ["shap_case_studies.json", "../reports/subgroup_audit.json"]:
        _validate_json(artifacts / name, errors)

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
    print("Artifact validation passed: model, metrics, valid predictions, SHAP, subgroup report and F1-F13 figures are present.")


if __name__ == "__main__":
    main()
