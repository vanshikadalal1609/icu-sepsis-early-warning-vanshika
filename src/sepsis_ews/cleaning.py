import numpy as np
import pandas as pd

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
    if "FiO2" in x:
        x["FiO2"] = pd.to_numeric(x.FiO2, errors="coerce")
        x.loc[x.FiO2 > 1, "FiO2"] /= 100
        x.loc[~x.FiO2.between(.20,1.0), "FiO2"] = np.nan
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
