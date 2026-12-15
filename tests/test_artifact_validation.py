import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_artifacts import validate


def test_artifact_validator_reports_missing_deliverables(tmp_path):
    errors = validate(tmp_path / "artifacts", tmp_path / "figures")
    assert any("metrics.json" in error for error in errors)
    assert any("F13_subgroup_performance.png" in error for error in errors)


def test_artifact_validator_accepts_required_file_presence(tmp_path):
    artifacts = tmp_path / "artifacts"
    figures = tmp_path / "figures"
    artifacts.mkdir()
    figures.mkdir()
    for name in ["metrics.json", "model.joblib", "test_predictions.csv",
                 "baseline_predictions.csv", "top_drivers.csv", "shap_global.csv",
                 "shap_case_studies.json"]:
        (artifacts / name).write_text("placeholder")
    (artifacts / "metrics.json").write_text('{"test":{},"threshold_protocol":{"selected_threshold":0.5},"test_clinical_event_metrics":{},"official_test_metrics":{},"logistic_regression_baseline":{},"news2_proxy_baseline":{}}')
    (artifacts / "shap_case_studies.json").write_text("[]")
    (artifacts / "test_predictions.csv").write_text("Patient_ID,Hour,risk_probability,alert_threshold,target,onset_hour,post_onset\n1,1,0.7,0.5,1,7,False\n")
    (artifacts / "top_drivers.csv").write_text("Patient_ID,Hour,driver_1,driver_2,driver_3\n1,1,HR,MAP,Resp\n")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "subgroup_audit.json").write_text("{}")
    for filename in ["F1_class_imbalance.png","F2_pre_onset_trajectories.png",
        "F3_lab_missingness_heatmap.png","F4_physiological_correlation.png",
        "F5_temporal_onset_distribution.png","F6_artifact_report.png",
        "F7_roc_precision_recall.png","F8_reliability_calibration.png",
        "F9_threshold_tradeoff.png","F10_lead_time_distribution.png",
        "F11_shap_global.png","F12_shap_patient_cases.png","F13_subgroup_performance.png"]:
        (figures / filename).write_bytes(b"image")
    assert validate(artifacts, figures) == []



def test_artifact_validator_rejects_out_of_range_probabilities(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "test_predictions.csv").write_text(
        "Patient_ID,Hour,risk_probability,alert_threshold,target,onset_hour,post_onset\n"
        "1,1,1.7,0.5,1,7,False\n"
    )
    errors = validate(artifacts, tmp_path / "figures")
    assert any("out-of-range risk probabilities" in error for error in errors)



def test_artifact_validator_rejects_duplicate_patient_hour_keys(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "test_predictions.csv").write_text(
        "Patient_ID,Hour,risk_probability,alert_threshold,target,onset_hour,post_onset\n"
        "1,1,0.7,0.5,1,7,False\n"
        "1,1,0.6,0.5,1,7,False\n"
    )
    errors = validate(artifacts, tmp_path / "figures")
    assert any("duplicate patient-hour keys" in error for error in errors)
