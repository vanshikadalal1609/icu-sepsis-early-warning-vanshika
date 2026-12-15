import numpy as np
import pandas as pd

ROLLING_VARS = ["HR","O2Sat","Temp","SBP","MAP","Resp","Lactate","Creatinine","WBC","Platelets","FiO2"]

def engineer_features(frame: pd.DataFrame, fill_limit: int = 6) -> pd.DataFrame:
    """Create past-only features; six-hour deltas require an actual six-hour gap."""
    x = frame.sort_values(["Patient_ID","Hour"], kind="mergesort").copy()
    excluded = {"Patient_ID","Hour","SepsisLabel","target","onset_hour","post_onset","Unnamed: 0"}
    numeric = [c for c in x.select_dtypes(include="number").columns if c not in excluded]
    # Capture missingness before patient-local forward fill.
    for col in numeric:
        x[f"{col}_missing"] = x[col].isna().astype("int8")
    x[numeric] = x.groupby("Patient_ID", sort=False)[numeric].ffill(limit=fill_limit)
    # A six-row lag is not necessarily six elapsed hours when records are irregular.
    # Oxygenation proxies use FiO2 as a fraction; no PaO2/PF ratio is available.
    if "O2Sat" in x and "FiO2" in x:
        x["SpO2_FiO2_ratio"] = x["O2Sat"] / x["FiO2"].where(x["FiO2"] > 0)
    if "SaO2" in x and "FiO2" in x:
        x["SaO2_FiO2_ratio"] = x["SaO2"] / x["FiO2"].where(x["FiO2"] > 0)
    grouped = x.groupby("Patient_ID", sort=False)
    lag_hour = grouped["Hour"].shift(6)
    for col in ROLLING_VARS:
        if col in x:
            lag_value = grouped[col].shift(6)
            x[f"{col}_delta_6h"] = (x[col] - lag_value).where((x["Hour"] - lag_hour) == 6)
    x = x.drop(columns=[c for c in ["Unnamed: 0"] if c in x])
    return x.replace([np.inf,-np.inf],np.nan)
