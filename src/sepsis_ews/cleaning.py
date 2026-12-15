import numpy as np
import pandas as pd

PHYSIOLOGICAL_RANGES={
 "HR":(20,250),"O2Sat":(50,100),"Temp":(25,45),"SBP":(30,300),
 "MAP":(15,200),"DBP":(10,200),"Resp":(3,80),"EtCO2":(1,100),
 "BaseExcess":(-40,40),"HCO3":(1,60),"pH":(6.5,8.0),"PaCO2":(5,150),
 "SaO2":(50,100),"AST":(0,10000),"BUN":(0,300),"Alkalinephos":(0,2000),
 "Calcium":(1,20),"Chloride":(50,150),"Creatinine":(0,30),
 "Bilirubin_direct":(0,50),"Glucose":(10,1000),"Lactate":(0,30),
 "Magnesium":(.2,10),"Phosphate":(.2,20),"Potassium":(1,10),
 "Bilirubin_total":(0,100),"TroponinI":(0,1000),"Hct":(5,80),
 "Hgb":(2,25),"PTT":(10,300),"WBC":(.1,300),"Fibrinogen":(50,1000),
 "Platelets":(1,2000),"Age":(0,120),"ICULOS":(1,1000)
}

def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    required = {"Patient_ID","Hour","SepsisLabel"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    x = df.copy()
    x["Patient_ID"] = pd.to_numeric(x.Patient_ID, errors="raise").astype("int32")
    x["Hour"] = pd.to_numeric(x.Hour, errors="raise").astype("int16")
    x["SepsisLabel"] = pd.to_numeric(x.SepsisLabel, errors="raise").fillna(0).astype("int8")
    if not x.SepsisLabel.isin([0,1]).all():
        raise ValueError("SepsisLabel must be binary")
    if x.duplicated(["Patient_ID","Hour"]).any():
        raise ValueError("Duplicate Patient_ID-Hour rows detected")
    for col,(low,high) in PHYSIOLOGICAL_RANGES.items():
        if col in x:
            x[col]=pd.to_numeric(x[col],errors="coerce")
            if col=="FiO2":
                x.loc[x[col]>1,col]/=100
            x.loc[~x[col].between(low,high),col]=np.nan
    if "FiO2" in x:
        x["FiO2"]=pd.to_numeric(x.FiO2,errors="coerce")
        x.loc[x.FiO2>1,x.columns.get_loc("FiO2") if False else "FiO2"]/=100
        x.loc[~x.FiO2.between(.20,1.0),"FiO2"]=np.nan
    for col in ["Gender","Unit1","Unit2"]:
        if col in x:
            x[col]=pd.to_numeric(x[col],errors="coerce")
            x.loc[~x[col].isin([0,1]),col]=np.nan
    x.loc[x["Hour"]<0,"Hour"]=np.nan
    if x["Hour"].isna().any():
        raise ValueError("Hour must be a non-negative integer")
    return x.sort_values(["Patient_ID","Hour"], kind="mergesort").reset_index(drop=True)

def make_six_hour_target(df: pd.DataFrame, horizon: int = 6) -> pd.DataFrame:
    """Infer onset = first positive-label hour + 6; predict onset in (t,t+horizon]."""
    if horizon < 1:
        raise ValueError("horizon must be a positive integer")
    x = df.copy()
    first_positive = x.loc[x["SepsisLabel"].eq(1)].groupby("Patient_ID")["Hour"].min() + 6
    x["onset_hour"] = x["Patient_ID"].map(first_positive)
    x["target"] = (x["onset_hour"].notna() & (x["Hour"] < x["onset_hour"]) &
                   (x["Hour"] + horizon >= x["onset_hour"])).astype("int8")
    # Preserve the complete stay for official challenge utility. Rows at/after
    # inferred onset are metadata-marked and excluded from model fitting/early metrics.
    x["post_onset"] = x["onset_hour"].notna() & (x["Hour"] >= x["onset_hour"])
    return x.reset_index(drop=True)
