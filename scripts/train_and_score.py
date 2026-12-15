from pathlib import Path
import argparse, json, gc
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sepsis_ews.cleaning import validate_frame, make_six_hour_target
from sepsis_ews.features import engineer_features
from sepsis_ews.splitting import split_patient_ids
from sepsis_ews.evaluation import metrics, threshold_for_specificity

def sample_patients(path, n_patients, seed):
    # Pass 1: patient-level sepsis status; pass 2: retrieve all hours for sampled patients.
    pieces=[]
    for c in pd.read_csv(path,usecols=["Patient_ID","SepsisLabel"],chunksize=250000):
        pieces.append(c.groupby("Patient_ID").SepsisLabel.max())
    ps=pd.concat(pieces).groupby(level=0).max().rename("septic").reset_index()
    n=min(n_patients,len(ps))
    chosen,_=train_test_split(ps.Patient_ID,train_size=n,random_state=seed,stratify=ps.septic)
    chosen=set(chosen.tolist()); del pieces,ps; gc.collect()
    chunks=[]
    for c in pd.read_csv(path,chunksize=100000,low_memory=False):
        z=c[c.Patient_ID.isin(chosen)]
        if len(z): chunks.append(z)
    d=pd.concat(chunks,ignore_index=True)
    for col in d.select_dtypes(include="float64"): d[col]=d[col].astype("float32")
    return d

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--output",default="artifacts")
    ap.add_argument("--patients",type=int,default=15000)
    ap.add_argument("--max-train-rows",type=int,default=250000)
    args=ap.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    raw=validate_frame(sample_patients(args.data,args.patients,42))
    print(f"Loaded sample: {raw.Patient_ID.nunique():,} patients, {len(raw):,} rows")
    d=make_six_hour_target(raw); del raw; gc.collect()
    d=engineer_features(d)
    ps=d.groupby("Patient_ID").target.max().rename("septic").reset_index()
    tr_ids,va_ids,te_ids=split_patient_ids(ps)
    train=d[d.Patient_ID.isin(tr_ids)]; valid=d[d.Patient_ID.isin(va_ids)]; test=d[d.Patient_ID.isin(te_ids)]
    features=[c for c in d.columns if c not in {"Patient_ID","Hour","SepsisLabel","target"}]
    pos=train[train.target==1]; neg=train[train.target==0]
    cap=max(len(pos),args.max_train_rows-len(pos))
    if len(neg)>cap: neg=neg.sample(n=cap,random_state=42)
    fit=pd.concat([pos,neg]).sample(frac=1,random_state=42)
    imputer=SimpleImputer(strategy="median")
    Xtr=imputer.fit_transform(fit[features]); Xva=imputer.transform(valid[features]); Xte=imputer.transform(test[features])
    model=lgb.LGBMClassifier(n_estimators=600,learning_rate=.04,num_leaves=31,
      subsample=.85,colsample_bytree=.85,reg_lambda=2,random_state=42,n_jobs=-1,verbosity=-1)
    model.fit(Xtr,fit.target,eval_set=[(Xva,valid.target)],
      callbacks=[lgb.early_stopping(50,verbose=False)])
    pva=model.predict_proba(Xva)[:,1]; pte=model.predict_proba(Xte)[:,1]
    threshold=threshold_for_specificity(valid.target,pva,.90)
    m=metrics(test.target,pte,threshold)
    ordered=test[["Patient_ID","Hour"]].copy(); ordered["alert"]=pte>=threshold
    ordered=ordered.sort_values(["Patient_ID","Hour"])
    prior=ordered.groupby("Patient_ID").alert.shift(fill_value=False)
    episodes=int((ordered.alert&~prior).sum())
    exposure=float((test.groupby("Patient_ID").Hour.max()+1).sum()/24)
    report={"sampled_patients":len(tr_ids|va_ids|te_ids),"train_patients":len(tr_ids),
      "validation_patients":len(va_ids),"test_patients":len(te_ids),"feature_count":len(features),
      "threshold_protocol":"selected on validation to target 90% specificity; frozen before test",
      "test":m,"test_alert_episode_starts":episodes,"test_patient_days":exposure,
      "episodes_per_100_patient_days":100*episodes/max(exposure,1e-9),
      "target":"inferred onset within next 6h; post-onset rows excluded"}
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    joblib.dump({"model":model,"imputer":imputer,"features":features,"threshold":threshold},out/"model.joblib")
    pred=test[["Patient_ID","Hour","target"]].copy(); pred["risk_probability"]=pte
    pred.to_csv(out/"test_predictions.csv",index=False)
    pd.DataFrame({"feature":features,"importance":model.feature_importances_}).sort_values(
       "importance",ascending=False).to_csv(out/"feature_importance.csv",index=False)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
