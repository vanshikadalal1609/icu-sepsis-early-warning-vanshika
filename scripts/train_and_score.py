from pathlib import Path
import argparse, json, gc
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sepsis_ews.cleaning import validate_frame, make_six_hour_target
from sepsis_ews.features import engineer_features
from sepsis_ews.splitting import split_patient_ids
from sepsis_ews.evaluation import metrics, threshold_for_specificity, alert_burden, news2_proxy_score, patient_bootstrap_ci, clinical_event_metrics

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
    ap.add_argument("--skip-logistic",action="store_true",help="Skip the scaled logistic-regression baseline")
    ap.add_argument("--bootstrap-reps",type=int,default=100,help="Patient-cluster bootstrap replicates for LightGBM test metrics")
    args=ap.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    raw=validate_frame(sample_patients(args.data,args.patients,42))
    print(f"Loaded sample: {raw.Patient_ID.nunique():,} patients, {len(raw):,} rows")
    d=make_six_hour_target(raw); del raw; gc.collect()
    d=engineer_features(d)
    ps=d.groupby("Patient_ID").target.max().rename("septic").reset_index()
    tr_ids,va_ids,te_ids=split_patient_ids(ps)
    train=d[d.Patient_ID.isin(tr_ids)]; valid=d[d.Patient_ID.isin(va_ids)]; test=d[d.Patient_ID.isin(te_ids)]
    features=[c for c in d.columns if c not in {"Patient_ID","Hour","SepsisLabel","target","onset_hour"}]
    pos=train[train.target==1]; neg=train[train.target==0]
    # Keep every positive row and at least an equal number of negatives; the cap is a target, not a hard limit.
    negative_cap=max(len(pos),args.max_train_rows-len(pos))
    if len(neg)>negative_cap: neg=neg.sample(n=negative_cap,random_state=42)
    fit=pd.concat([pos,neg]).sample(frac=1,random_state=42)
    imputer=SimpleImputer(strategy="median",keep_empty_features=True)
    Xtr=imputer.fit_transform(fit[features]); Xva=imputer.transform(valid[features]); Xte=imputer.transform(test[features])
    logistic_report=None
    if not args.skip_logistic:
      scaler=StandardScaler()
      Xtr_scaled=scaler.fit_transform(Xtr)
      Xva_scaled=scaler.transform(Xva)
      Xte_scaled=scaler.transform(Xte)
      logistic=LogisticRegression(C=0.1,class_weight="balanced",solver="lbfgs",
          max_iter=150,random_state=42)
      logistic.fit(Xtr_scaled,fit.target)
      pva_log=logistic.predict_proba(Xva_scaled)[:,1]
      pte_log=logistic.predict_proba(Xte_scaled)[:,1]
      log_threshold=threshold_for_specificity(valid.target,pva_log,.90)
      logistic_report={"threshold":float(log_threshold),
          "validation":metrics(valid.target,pva_log,log_threshold),
          "test":metrics(test.target,pte_log,log_threshold)}
      joblib.dump({"model":logistic,"scaler":scaler,"imputer":imputer,
          "features":features,"threshold":log_threshold},out/"logistic_baseline.joblib")
    model=lgb.LGBMClassifier(n_estimators=600,learning_rate=.04,num_leaves=31,
      subsample=.85,colsample_bytree=.85,reg_lambda=2,random_state=42,n_jobs=-1,verbosity=-1)
    model.fit(Xtr,fit.target,eval_set=[(Xva,valid.target)],
      callbacks=[lgb.early_stopping(50,verbose=False)])
    pva=model.predict_proba(Xva)[:,1]; pte=model.predict_proba(Xte)[:,1]
    threshold=threshold_for_specificity(valid.target,pva,.90)
    m=metrics(test.target,pte,threshold)
    confidence_intervals=patient_bootstrap_ci(test.target,pte,test.Patient_ID,threshold,args.bootstrap_reps)
    burden=alert_burden(test.Patient_ID,test.Hour,pte,threshold)
    event_metrics=clinical_event_metrics(test,pte,threshold)
    news_valid,news_valid_components=news2_proxy_score(valid)
    news_test,news_test_components=news2_proxy_score(test)
    news_valid_mask=news_valid.notna()
    news_test_mask=news_test.notna()
    news2_report=None
    if news_valid_mask.any() and news_test_mask.any():
      news_threshold=threshold_for_specificity(valid.loc[news_valid_mask,"target"],news_valid.loc[news_valid_mask],.90)
      news2_report={"description":"Partial NEWS2-inspired score; consciousness/GCS unavailable and FiO2 is only an oxygen-support proxy.",
        "minimum_observed_components":4,
        "validation_coverage":float(news_valid_mask.mean()),
        "test_coverage":float(news_test_mask.mean()),
        "mean_observed_components_test":float(news_test_components.mean()),
        "threshold":float(news_threshold),
        "test":metrics(test.loc[news_test_mask,"target"],news_test.loc[news_test_mask],news_threshold)}
    report={"sampled_patients":len(tr_ids|va_ids|te_ids),"train_patients":len(tr_ids),
      "validation_patients":len(va_ids),"test_patients":len(te_ids),"feature_count":len(features),
      "training_rows":len(fit),"positive_training_rows":int(fit.target.sum()),
      "threshold_protocol":"selected on validation to target 90% specificity; frozen before test",
      "test":m,"test_confidence_intervals":confidence_intervals,"test_alert_burden":burden,"test_clinical_event_metrics":event_metrics,"logistic_regression_baseline":logistic_report,"news2_proxy_baseline":news2_report,
      "target":"inferred onset within next 6h; post-onset rows excluded"}
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    joblib.dump({"model":model,"imputer":imputer,"features":features,"threshold":threshold},out/"model.joblib")
    pred=test[["Patient_ID","Hour","target","onset_hour"]].copy(); pred["risk_probability"]=pte
    pred.to_csv(out/"test_predictions.csv",index=False)
    pd.DataFrame({"feature":features,"importance":model.feature_importances_}).sort_values(
       "importance",ascending=False).to_csv(out/"feature_importance.csv",index=False)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
