import pandas as pd
import pytest
from sepsis_ews.cleaning import validate_frame, make_six_hour_target
from sepsis_ews.features import engineer_features
from sepsis_ews.splitting import split_patient_ids
from sepsis_ews.evaluation import alert_burden, news2_proxy_score

def test_validator_rejects_duplicate_patient_hour():
    d=pd.DataFrame({"Patient_ID":[1,1],"Hour":[0,0],"SepsisLabel":[0,0]})
    with pytest.raises(ValueError): validate_frame(d)

def test_onset_target_excludes_post_onset():
    d=pd.DataFrame({"Patient_ID":[1]*10,"Hour":list(range(10)),
       "SepsisLabel":[0,0,0,0,1,1,1,1,1,1]})
    z=make_six_hour_target(d)
    assert z.target.sum()==6
    assert (z.Hour<10).all()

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
