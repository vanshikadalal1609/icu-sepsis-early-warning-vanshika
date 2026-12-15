import numpy as np
import pandas as pd

ROLLING_VARS = ["HR","O2Sat","Temp","SBP","MAP","Resp","Lactate","Creatinine","WBC","Platelets","FiO2"]

def engineer_features(frame: pd.DataFrame, fill_limit: int = 6) -> pd.DataFrame:
    x = frame.sort_values(["Patient_ID","Hour"], kind="mergesort").copy()
    excluded = {"Patient_ID","Hour","SepsisLabel","target","Unnamed: 0"}
    numeric = [c for c in x.select_dtypes(include="number").columns if c not in excluded]
    # Missingness is clinically informative and is captured before forward filling.
    for col in numeric:
        x[f"{col}_missing"] = x[col].isna().astype("int8")
    x[numeric] = x.groupby("Patient_ID", sort=False)[numeric].ffill(limit=fill_limit)
    for col in ROLLING_VARS:
        if col in x:
            x[f"{col}_delta_6h"] = x.groupby("Patient_ID", sort=False)[col].diff(6)
    x = x.drop(columns=[c for c in ["Unnamed: 0"] if c in x])
    return x.replace([np.inf,-np.inf],np.nan)
