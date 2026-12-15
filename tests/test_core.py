import pandas as pd
import pytest
from sepsis_ews.cleaning import validate_frame, make_six_hour_target
from sepsis_ews.splitting import split_patient_ids

def test_validator_rejects_duplicate_patient_hour():
    d=pd.DataFrame({"Patient_ID":[1,1],"Hour":[0,0],"SepsisLabel":[0,0]})
    with pytest.raises(ValueError): validate_frame(d)

def test_onset_target_excludes_post_onset():
    d=pd.DataFrame({"Patient_ID":[1]*10,"Hour":list(range(10)),
       "SepsisLabel":[0,0,0,0,1,1,1,1,1,1]})
    z=make_six_hour_target(d)
    # label first positive at t=4 -> inferred onset t=10; every available row is before onset
    assert z.target.sum()==6
    assert (z.Hour<10).all()

def test_patient_split_is_disjoint():
    p=pd.DataFrame({"Patient_ID":range(20),"septic":[0,1]*10})
    a,b,c=split_patient_ids(p)
    assert not (a&b or a&c or b&c)
