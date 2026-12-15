import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


def test_dashboard_renders_with_minimal_research_artifacts(tmp_path, monkeypatch):
    """Exercise the Streamlit page with a tiny, synthetic held-out cohort."""
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    figures = tmp_path / "reports" / "figures"
    figures.mkdir(parents=True)

    rows = []
    for patient_id, onset, sepsis_label in [(101, 10, 1), (202, None, 0)]:
        for hour in [4, 5, 6]:
            rows.append({
                "Patient_ID": patient_id,
                "Hour": hour,
                "SepsisLabel": sepsis_label if onset is not None and hour >= onset - 6 else 0,
                "target": int(onset is not None and onset - 6 <= hour < onset),
                "onset_hour": onset,
                "post_onset": False,
                "Age": 65,
                "Gender": 0,
                "Unit1": 1,
                "Unit2": 0,
                "risk_probability": 0.8 if patient_id == 101 else 0.7,
                "HR": 100.0,
                "MAP": 65.0,
                "Resp": 22.0,
                "O2Sat": 94.0,
                "Lactate": 2.5,
                "shock_index": 0.9,
                "HR_delta_6h": 5.0,
                "MAP_delta_6h": -2.0,
                "Resp_delta_6h": 2.0,
                "cardiovascular_flag": 1,
                "respiratory_flag": 0,
                "renal_flag": 0,
                "coagulation_flag": 0,
                "hepatic_flag": 0,
                "hypoperfusion_flag": 1,
                "news2_proxy_score": 5.0,
                "qsofa_proxy_score": 1.0,
                "sirs_proxy_score": 2.0,
                "SpO2_FiO2_ratio": 235.0,
            })
    pd.DataFrame(rows).to_csv(artifacts / "test_predictions.csv", index=False)
    (artifacts / "metrics.json").write_text(json.dumps({
        "threshold_protocol": {
            "selected_threshold": 0.5,
            "grid": [{
                "threshold": 0.5,
                "validation_sensitivity": 0.8,
                "validation_episodes_per_100_patient_days": 10.0,
            }],
        },
        "test": {
            "pr_auc": 0.2,
            "roc_auc": 0.8,
            "sensitivity": 0.6,
            "specificity": 0.9,
            "precision": 0.1,
        },
        "official_test_metrics": {"normalized_utility": 0.3},
    }))

    app = AppTest.from_file(str(repo_root / "dashboard" / "app.py"), default_timeout=30).run()
    assert not app.exception, [str(exc.value) for exc in app.exception]
    assert any("Ward triage board" in item.value for item in app.subheader)
    assert any("Patient bedside drill-down" in item.value for item in app.subheader)
