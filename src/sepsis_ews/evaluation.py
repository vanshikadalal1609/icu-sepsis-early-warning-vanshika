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
