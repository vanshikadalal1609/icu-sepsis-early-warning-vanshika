import numpy as np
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
