import numpy as np
import pandas as pd

ROLLING_VARS = ["HR","O2Sat","Temp","SBP","MAP","Resp","Lactate","Creatinine","WBC","Platelets","FiO2"]
ROLLING_STD_VARS = ["HR","O2Sat","Temp","SBP","MAP","Resp","Lactate"]

def engineer_features(frame: pd.DataFrame, fill_limit: int = 6) -> pd.DataFrame:
    """Create past-only physiological, missingness, rolling and delta features."""
    x=frame.sort_values(["Patient_ID","Hour"],kind="mergesort").copy()
    excluded={"Patient_ID","Hour","SepsisLabel","target","onset_hour","post_onset","Unnamed: 0"}
    numeric=[c for c in x.select_dtypes(include="number").columns if c not in excluded]
    # Missingness is captured before patient-local, past-only LOCF.
    for col in numeric:
        x[f"{col}_missing"]=x[col].isna().astype("int8")
    hour_gap=x.groupby("Patient_ID",sort=False)["Hour"].diff().ne(1)
    x["_timeline_segment"]=hour_gap.groupby(x["Patient_ID"],sort=False).cumsum()
    x[numeric]=x.groupby(["Patient_ID","_timeline_segment"],sort=False)[numeric].ffill(limit=fill_limit)
    x=x.drop(columns="_timeline_segment")

    # Oxygenation ratios use FiO2 as a fraction. PaO2 is not available; do not create P/F.
    if "O2Sat" in x and "FiO2" in x:
        x["SpO2_FiO2_ratio"]=x["O2Sat"]/x["FiO2"].where(x["FiO2"]>0)
    if "SaO2" in x and "FiO2" in x:
        x["SaO2_FiO2_ratio"]=x["SaO2"]/x["FiO2"].where(x["FiO2"]>0)

    grouped=x.groupby("Patient_ID",sort=False)
    hour_lag_5=grouped["Hour"].shift(5)
    hour_lag_6=grouped["Hour"].shift(6)
    exact_six_hours=(x["Hour"]-hour_lag_6)==6
    for col in ROLLING_VARS:
        if col not in x: continue
        lag_value=grouped[col].shift(6)
        x[f"{col}_delta_6h"]=(x[col]-lag_value).where(exact_six_hours)
        # Six hourly observations, including current hour; suppress windows spanning gaps.
        roll=grouped[col].rolling(window=6,min_periods=6)
        mean=roll.mean().reset_index(level=0,drop=True)
        x[f"{col}_rolling_mean_6h"]=mean.where((x["Hour"]-hour_lag_5)==5)
        if col in ROLLING_STD_VARS:
            std=roll.std().reset_index(level=0,drop=True)
            x[f"{col}_rolling_std_6h"]=std.where((x["Hour"]-hour_lag_5)==5)
    if "Lactate" in x:
        prior=grouped["Lactate"].shift(6)
        x["lactate_clearance_6h"]=((prior-x["Lactate"])/prior.where(prior>0)).where(exact_six_hours)

    # Bedside score proxies. Consciousness/GCS is unavailable, so qSOFA is only a two-component proxy.
    if "SBP" in x and "Resp" in x:
        qsofa=pd.DataFrame({"sbp":(x.SBP<=100).where(x.SBP.notna()),
                            "resp":(x.Resp>=22).where(x.Resp.notna())},index=x.index)
        x["qsofa_components_observed"]=qsofa.notna().sum(axis=1).astype("int8")
        x["qsofa_proxy_score"]=qsofa.astype("float64").sum(axis=1,min_count=2)

    sirs={}
    if "HR" in x: sirs["hr"]=(x.HR>90).where(x.HR.notna())
    if "Temp" in x: sirs["temp"]=((x.Temp<36)|(x.Temp>38)).where(x.Temp.notna())
    if "Resp" in x or "PaCO2" in x:
        rr=(x["Resp"]>20) if "Resp" in x else pd.Series(False,index=x.index)
        co2=(x["PaCO2"]<32) if "PaCO2" in x else pd.Series(False,index=x.index)
        observed=(x["Resp"].notna() if "Resp" in x else False) | (x["PaCO2"].notna() if "PaCO2" in x else False)
        sirs["resp_or_paco2"]=(rr|co2).where(observed)
    if "WBC" in x: sirs["wbc"]=((x.WBC<4)|(x.WBC>12)).where(x.WBC.notna())
    if sirs:
        sirs_frame=pd.DataFrame(sirs,index=x.index)
        x["sirs_components_observed"]=sirs_frame.notna().sum(axis=1).astype("int8")
        x["sirs_proxy_score"]=sirs_frame.astype("float64").sum(axis=1,min_count=3)

    # Common derived haemodynamic measures and transparent organ-system flags.
    if "HR" in x and "SBP" in x:
        x["shock_index"]=x["HR"]/x["SBP"].where(x["SBP"]>0)
    if "SBP" in x and "DBP" in x:
        x["pulse_pressure"]=x["SBP"]-x["DBP"]
    flag_specs={
      "cardiovascular_flag":(("MAP",65,"lt"),("SBP",90,"lt")),
      "respiratory_flag":(("O2Sat",90,"lt"),("FiO2",.40,"ge")),
      "renal_flag":(("Creatinine",2.0,"gt"),),
      "coagulation_flag":(("Platelets",100,"lt"),),
      "hepatic_flag":(("Bilirubin_total",2.0,"gt"),),
      "hypoperfusion_flag":(("Lactate",2.0,"gt"),)
    }
    for flag,specs in flag_specs.items():
        conditions=[]
        for col,cut,op in specs:
            if col not in x: continue
            if op=="lt": conditions.append(x[col]<cut)
            elif op=="gt": conditions.append(x[col]>cut)
            else: conditions.append(x[col]>=cut)
        if conditions:
            observed=pd.concat([x[c[0]].notna() for c in specs if c[0] in x],axis=1).any(axis=1)
            combined=conditions[0]
            for condition in conditions[1:]: combined=combined|condition
            x[flag]=combined.astype("float64").where(observed)

    x=x.drop(columns=[c for c in ["Unnamed: 0"] if c in x])
    return x.replace([np.inf,-np.inf],np.nan)
