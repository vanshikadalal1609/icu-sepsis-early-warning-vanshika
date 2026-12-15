import pandas as pd
import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_and_score import official_utility
from sepsis_ews.cleaning import validate_frame, make_six_hour_target
from sepsis_ews.features import engineer_features
from sepsis_ews.splitting import split_patient_ids
from sepsis_ews.evaluation import alert_burden, news2_proxy_score, patient_bootstrap_ci, clinical_event_metrics

def test_validator_rejects_duplicate_patient_hour():
    d=pd.DataFrame({"Patient_ID":[1,1],"Hour":[0,0],"SepsisLabel":[0,0]})
    with pytest.raises(ValueError): validate_frame(d)

def test_onset_target_excludes_post_onset():
    d=pd.DataFrame({"Patient_ID":[1]*12,"Hour":list(range(12)),
       "SepsisLabel":[0,0,0,0,1,1,1,1,1,1,1,1]})
    z=make_six_hour_target(d)
    assert z.target.sum()==6
    assert len(z)==12  # full timeline retained for official utility scoring
    assert z.post_onset.sum()==2
    assert z.loc[z.post_onset,"target"].eq(0).all()

def test_patient_split_is_disjoint():
    p=pd.DataFrame({"Patient_ID":range(20),"septic":[0,1]*10})
    a,b,c=split_patient_ids(p)
    assert not (a&b or a&c or b&c)

def test_six_hour_delta_requires_exact_elapsed_hours():
    d=pd.DataFrame({"Patient_ID":[1,1,1,1,1,1,1],
      "Hour":[0,1,2,3,4,5,7],"SepsisLabel":[0]*7,
      "HR":[70,71,72,73,74,75,77]})
    z=engineer_features(d)
    # The seventh row is seven elapsed hours after row 0, not six.
    assert pd.isna(z.loc[z.Hour.eq(7),"HR_delta_6h"]).all()

def test_alert_episode_restarts_after_observation_gap():
    burden=alert_burden([1,1,1,1],[0,1,4,5],[.9,.9,.9,.9],.5)
    assert burden["alert_episode_starts"]==2
    assert burden["monitored_patient_days"]==pytest.approx(4/24)

def test_partial_news2_proxy_scoring_and_missingness():
    d=pd.DataFrame({"HR":[40,None],"SBP":[220,None],"Resp":[25,20],
      "Temp":[40,None],"O2Sat":[90,None],"FiO2":[.4,None]})
    score,observed=news2_proxy_score(d)
    assert score.iloc[0]==16
    assert observed.iloc[0]==6
    assert pd.isna(score.iloc[1])

def test_patient_bootstrap_returns_cluster_intervals():
    y=[0,1,0,0,1,0,0,1]
    p=[.1,.8,.2,.3,.7,.4,.1,.9]
    ids=[1,1,2,2,3,3,4,4]
    result=patient_bootstrap_ci(y,p,ids,.5,n_boot=20,seed=7)
    assert result["patients"]==4
    assert result["replicates"]==20
    assert result["intervals"]["pr_auc"]["lower_95"] <= result["intervals"]["pr_auc"]["upper_95"]

def test_fio2_percent_normalization_and_extreme_rejection():
    d=pd.DataFrame({"Patient_ID":[1,1,1],"Hour":[0,1,2],
      "SepsisLabel":[0,0,0],"FiO2":[.4,40,4000]})
    z=validate_frame(d)
    assert z.FiO2.iloc[0]==pytest.approx(.4)
    assert z.FiO2.iloc[1]==pytest.approx(.4)
    assert pd.isna(z.FiO2.iloc[2])

def test_target_rejects_nonpositive_horizon():
    d=pd.DataFrame({"Patient_ID":[1],"Hour":[0],"SepsisLabel":[0]})
    with pytest.raises(ValueError):
        make_six_hour_target(d,horizon=0)

def test_oxygenation_ratios_use_fio2_fraction():
    d=pd.DataFrame({"Patient_ID":[1],"Hour":[0],"SepsisLabel":[0],
      "O2Sat":[96.0],"SaO2":[94.0],"FiO2":[.4]})
    z=engineer_features(validate_frame(d))
    assert z.SpO2_FiO2_ratio.iloc[0]==pytest.approx(240.0)
    assert z.SaO2_FiO2_ratio.iloc[0]==pytest.approx(235.0)

def test_patient_detection_and_lead_time_metrics():
    d=pd.DataFrame({"Patient_ID":[1,1,2,2],"Hour":[8,9,0,1],
      "target":[1,1,0,0],"onset_hour":[10,10,None,None]})
    result=clinical_event_metrics(d,[.9,.1,.8,.1],.5)
    assert result["septic_patients"]==1
    assert result["detected_septic_patients_by_onset"]==1
    assert result["median_lead_time_hours"]==pytest.approx(2.0)
    assert result["false_alert_share_of_all_alert_hours"]==pytest.approx(.5)

def test_alert_burden_reports_never_septic_episode_share():
    result=alert_burden([1,1,2,2],[0,1,0,1],[.9,.9,.9,.9],.5,[0,0,1,1])
    assert result["alert_episode_starts"]==2
    assert result["never_septic_episode_starts"]==1
    assert result["pct_episodes_in_never_septic_patients"]==pytest.approx(50.0)

def test_official_physionet_evaluator_accepts_full_patient_timelines():
    d=pd.DataFrame({"Patient_ID":[1,1,1,2,2],"Hour":[0,1,2,0,1],
      "SepsisLabel":[0,0,1,0,0]})
    result=official_utility(d,[.1,.2,.8,.1,.1],.5)
    assert "normalized_utility" in result
    assert np.isfinite(result["normalized_utility"])
