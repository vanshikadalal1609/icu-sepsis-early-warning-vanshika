import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score,roc_auc_score,confusion_matrix,
                             brier_score_loss)

def metrics(y, p, threshold):
    y=np.asarray(y); p=np.asarray(p); pred=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"pr_auc":float(average_precision_score(y,p)),
      "roc_auc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
      "sensitivity":float(tp/(tp+fn)) if tp+fn else None,
      "specificity":float(tn/(tn+fp)) if tn+fp else None,
      "precision":float(tp/(tp+fp)) if tp+fp else None,
      "brier":float(brier_score_loss(y,p)),"threshold":float(threshold),
      "tp":int(tp),"fp":int(fp),"tn":int(tn),"fn":int(fn)}

def threshold_for_specificity(y,p,target=.90):
    y=np.asarray(y); p=np.asarray(p)
    feasible=[]
    for t in np.unique(np.r_[0.,p,1.]):
        pred=p>=t; neg=y==0
        spec=np.sum(neg&~pred)/max(np.sum(neg),1)
        if spec>=target: feasible.append(float(t))
    return min(feasible) if feasible else 1.0

def alert_burden(patient_ids, hours, probabilities, threshold):
    """Count new alert episodes; a gap in hourly observations starts a new episode."""
    z=pd.DataFrame({"Patient_ID":patient_ids,"Hour":hours,
                    "alert":np.asarray(probabilities)>=threshold})
    z=z.sort_values(["Patient_ID","Hour"],kind="mergesort")
    grouped=z.groupby("Patient_ID",sort=False)
    previous_alert=grouped.alert.shift(fill_value=False)
    previous_hour=grouped.Hour.shift()
    contiguous=(z.Hour-previous_hour)==1
    starts=z.alert & (~previous_alert | ~contiguous)
    monitored_patient_days=len(z)/24.0
    return {"alert_episode_starts":int(starts.sum()),
            "monitored_patient_days":float(monitored_patient_days),
            "episodes_per_100_patient_days":float(100*starts.sum()/max(monitored_patient_days,1e-9))}

def news2_proxy_score(frame, minimum_components=4):
    """Partial NEWS2-inspired score from available vitals; not a validated NEWS2 score.

    Consciousness/GCS is absent from the source data. FiO2 is used only as a
    supplemental-oxygen proxy. Rows with fewer than minimum_components observed
    components are returned as missing rather than assigned an artificially low score.
    """
    def score_column(name, conditions, choices, default=0):
        values=pd.to_numeric(frame[name],errors="coerce")
        result=pd.Series(np.select(conditions,choices,default=default),index=frame.index,dtype="float64")
        return result.where(values.notna())

    components={}
    if "HR" in frame:
        v=pd.to_numeric(frame.HR,errors="coerce")
        components["hr"]=score_column("HR",[v<=40,v<=50,v<=90,v<=110,v<=130],[3,1,0,1,2],default=3)
    if "SBP" in frame:
        v=pd.to_numeric(frame.SBP,errors="coerce")
        components["sbp"]=score_column("SBP",[v<=90,v<=100,v<=110,v>=220],[3,2,1,3])
    if "Resp" in frame:
        v=pd.to_numeric(frame.Resp,errors="coerce")
        components["resp"]=score_column("Resp",[v<=8,v<=11,v<=20,v<=24],[3,1,0,2],default=3)
    if "Temp" in frame:
        v=pd.to_numeric(frame.Temp,errors="coerce")
        components["temp"]=score_column("Temp",[v<=35,v<=36,v<=38,v<=39],[3,1,0,1],default=2)
    if "O2Sat" in frame:
        v=pd.to_numeric(frame.O2Sat,errors="coerce")
        components["spo2"]=score_column("O2Sat",[v<=91,v<=93,v<=95],[3,2,1])
    if "FiO2" in frame:
        v=pd.to_numeric(frame.FiO2,errors="coerce")
        oxygen=pd.Series(np.where(v>.21,2,0),index=frame.index,dtype="float64")
        components["oxygen_proxy"]=oxygen.where(v.notna())
    if not components:
        return pd.Series(np.nan,index=frame.index),pd.Series(0,index=frame.index,dtype="int8")
    matrix=pd.DataFrame(components,index=frame.index)
    observed=matrix.notna().sum(axis=1).astype("int8")
    score=matrix.sum(axis=1,min_count=minimum_components).where(observed>=minimum_components)
    return score,observed

def patient_bootstrap_ci(y, probabilities, patient_ids, threshold, n_boot=100, seed=42):
    """Percentile confidence intervals using patient-cluster bootstrap resampling."""
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    y=np.asarray(y,dtype=int)
    probabilities=np.asarray(probabilities,dtype=float)
    patient_ids=np.asarray(patient_ids)
    if not (len(y)==len(probabilities)==len(patient_ids)):
        raise ValueError("y, probabilities, and patient_ids must have equal lengths")
    unique, inverse=np.unique(patient_ids,return_inverse=True)
    rows_by_patient=[np.flatnonzero(inverse==i) for i in range(len(unique))]
    rng=np.random.default_rng(seed)
    names=["pr_auc","roc_auc","sensitivity","specificity","precision","brier"]
    samples={name:[] for name in names}
    for _ in range(n_boot):
        draw=rng.integers(0,len(unique),size=len(unique))
        indices=np.concatenate([rows_by_patient[i] for i in draw])
        result=metrics(y[indices],probabilities[indices],threshold)
        for name in names:
            value=result[name]
            if value is not None and np.isfinite(value):
                samples[name].append(float(value))
    intervals={}
    for name,values in samples.items():
        intervals[name]=({"lower_95":float(np.percentile(values,2.5)),
                          "upper_95":float(np.percentile(values,97.5))}
                         if values else {"lower_95":None,"upper_95":None})
    return {"method":"patient-cluster bootstrap percentile interval",
            "replicates":int(n_boot),"patients":int(len(unique)),"intervals":intervals}
