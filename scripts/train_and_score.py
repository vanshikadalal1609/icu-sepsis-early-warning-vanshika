from pathlib import Path
import argparse, json, gc, sys, tempfile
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
from sepsis_ews.evaluation import (metrics, threshold_for_specificity, alert_burden,
    news2_proxy_score, patient_bootstrap_ci, clinical_event_metrics)

# Official PhysioNet/CinC 2019 evaluator, retained under its BSD-2-Clause license.
sys.path.insert(0,str(Path(__file__).resolve().parent/"vendor"))
from evaluate_sepsis_score import evaluate_sepsis_score, compute_prediction_utility

def sample_patients(path, n_patients, seed):
    """Read in chunks, sample patients by patient-level sepsis status, then retrieve all hours."""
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

def official_utility(frame, probabilities, threshold):
    """Call the official evaluator with one PSV label/prediction pair per complete patient stay."""
    if len(frame)!=len(probabilities):
        raise ValueError("One probability is required for every patient-hour")
    probability_series=pd.Series(np.asarray(probabilities,dtype=float),index=frame.index)
    with tempfile.TemporaryDirectory(prefix="physionet_eval_") as tmp:
        root=Path(tmp); labels_dir=root/"labels"; predictions_dir=root/"predictions"
        labels_dir.mkdir(); predictions_dir.mkdir()
        ordered=frame.sort_values(["Patient_ID","Hour"],kind="mergesort")
        for patient_id,group in ordered.groupby("Patient_ID",sort=True):
            name=f"patient_{int(patient_id):08d}.psv"
            pd.DataFrame({"SepsisLabel":group.SepsisLabel.astype(int)}).to_csv(
                labels_dir/name,sep="|",index=False)
            p=probability_series.loc[group.index].to_numpy()
            pd.DataFrame({"PredictedProbability":p,
                          "PredictedLabel":(p>=threshold).astype(int)}).to_csv(
                predictions_dir/name,sep="|",index=False)
        auroc,auprc,accuracy,f_measure,utility=evaluate_sepsis_score(
            str(labels_dir),str(predictions_dir))
    return {"official_auroc":float(auroc),"official_auprc":float(auprc),
            "official_accuracy":float(accuracy),"official_f_measure":float(f_measure),
            "normalized_utility":float(utility)}

def patient_bootstrap_official_utility(frame, probabilities, threshold, n_boot=200, seed=42):
    """Patient-cluster bootstrap CI using the official challenge utility function per patient."""
    probability_series=pd.Series(np.asarray(probabilities,dtype=float),index=frame.index)
    components=[]
    for _,group in frame.sort_values(["Patient_ID","Hour"],kind="mergesort").groupby("Patient_ID",sort=True):
        labels=group.SepsisLabel.to_numpy(dtype=int)
        predicted=(probability_series.loc[group.index].to_numpy()>=threshold).astype(int)
        n=len(labels)
        best=np.zeros(n,dtype=int)
        if np.any(labels):
            dt_early,dt_optimal,dt_late=-12,-6,3
            t_sepsis=int(np.argmax(labels))-dt_optimal
            best[max(0,t_sepsis+dt_early):min(t_sepsis+dt_late+1,n)]=1
        worst=1-best
        inaction=np.zeros(n,dtype=int)
        observed_u=compute_prediction_utility(labels,predicted)
        best_u=compute_prediction_utility(labels,best)
        inaction_u=compute_prediction_utility(labels,inaction)
        components.append((observed_u,best_u,inaction_u))
    values=np.asarray(components,dtype=float)
    def normalized(sample):
        observed,best,inaction=values[sample].sum(axis=0)
        denominator=best-inaction
        return (observed-inaction)/denominator if denominator else np.nan
    point=normalized(np.arange(len(values)))
    rng=np.random.default_rng(seed)
    stats=[]
    for _ in range(n_boot):
        sample=rng.integers(0,len(values),size=len(values))
        score=normalized(sample)
        if np.isfinite(score): stats.append(float(score))
    return {"point_estimate":float(point),
            "lower_95":float(np.percentile(stats,2.5)) if stats else None,
            "upper_95":float(np.percentile(stats,97.5)) if stats else None,
            "method":"patient-cluster bootstrap using official compute_prediction_utility",
            "replicates":int(n_boot),"patients":int(len(values))}

def select_utility_threshold(valid_full, valid_early, probabilities_full,
                             probabilities_early, specificity_floor=.90):
    """Select threshold on validation only: maximize official utility subject to specificity floor."""
    grid=[]
    for threshold in np.round(np.arange(.05,1.00,.05),2):
        early=metrics(valid_early.target,probabilities_early,float(threshold))
        official=official_utility(valid_full,probabilities_full,float(threshold))
        burden=alert_burden(valid_full.Patient_ID,valid_full.Hour,probabilities_full,float(threshold),valid_full.SepsisLabel,~valid_full.post_onset)
        grid.append({"threshold":float(threshold),"validation_specificity":early["specificity"],
                     "validation_sensitivity":early["sensitivity"],
                     "validation_normalized_utility":official["normalized_utility"],
                     "validation_episodes_per_100_patient_days":burden["episodes_per_100_patient_days"]})
    eligible=[row for row in grid if row["validation_specificity"] is not None
              and row["validation_specificity"]>=specificity_floor]
    candidates=eligible if eligible else grid
    selected=max(candidates,key=lambda row:row["validation_normalized_utility"])
    return selected["threshold"],{"selection_rule":"maximize official normalized utility among validation thresholds meeting at least 90% specificity; if none qualify, maximize utility over the full grid",
      "specificity_floor":specificity_floor,"selected_threshold":selected["threshold"],
      "selected_validation_row":selected,"grid":grid}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--output",default="artifacts")
    ap.add_argument("--patients",type=int,default=15000)
    ap.add_argument("--max-train-rows",type=int,default=250000)
    ap.add_argument("--skip-logistic",action="store_true",help="Skip the scaled logistic-regression baseline")
    ap.add_argument("--bootstrap-reps",type=int,default=200,help="Patient-cluster bootstrap replicates for LightGBM test metrics")
    args=ap.parse_args(); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    raw=validate_frame(sample_patients(args.data,args.patients,42))
    print(f"Loaded sample: {raw.Patient_ID.nunique():,} patients, {len(raw):,} rows")
    d=engineer_features(make_six_hour_target(raw)); del raw; gc.collect()

    # Split on patient-level SepsisLabel status; no patient crosses partitions.
    patient_summary=d.groupby("Patient_ID").SepsisLabel.max().rename("septic").reset_index()
    tr_ids,va_ids,te_ids=split_patient_ids(patient_summary)
    train_all=d[d.Patient_ID.isin(tr_ids)]
    valid_all=d[d.Patient_ID.isin(va_ids)]
    test_all=d[d.Patient_ID.isin(te_ids)]

    # The classifier learns only from pre-onset hours. Full validation/test timelines
    # are retained separately for official utility and patient-level event evaluation.
    train=train_all[~train_all.post_onset]
    valid=valid_all[~valid_all.post_onset]
    test=test_all[~test_all.post_onset]
    features=[c for c in d.columns if c not in {
        "Patient_ID","Hour","SepsisLabel","target","onset_hour","post_onset"}]
    pos=train[train.target==1]; neg=train[train.target==0]
    negative_cap=max(len(pos),args.max_train_rows-len(pos))
    if len(neg)>negative_cap: neg=neg.sample(n=negative_cap,random_state=42)
    fit=pd.concat([pos,neg]).sample(frac=1,random_state=42)
    imputer=SimpleImputer(strategy="median",keep_empty_features=True)
    Xtr=imputer.fit_transform(fit[features])
    Xva=imputer.transform(valid[features]); Xte=imputer.transform(test[features])
    Xva_full=imputer.transform(valid_all[features]); Xte_full=imputer.transform(test_all[features])

    logistic_report=None
    if not args.skip_logistic:
        scaler=StandardScaler()
        Xtr_scaled=scaler.fit_transform(Xtr)
        Xva_scaled=scaler.transform(Xva); Xte_scaled=scaler.transform(Xte)
        Xva_full_scaled=scaler.transform(Xva_full); Xte_full_scaled=scaler.transform(Xte_full)
        logistic=LogisticRegression(C=0.1,class_weight="balanced",solver="lbfgs",
            max_iter=150,random_state=42)
        logistic.fit(Xtr_scaled,fit.target)
        pva_log=logistic.predict_proba(Xva_scaled)[:,1]
        pte_log=logistic.predict_proba(Xte_scaled)[:,1]
        pva_log_full=logistic.predict_proba(Xva_full_scaled)[:,1]
        pte_log_full=logistic.predict_proba(Xte_full_scaled)[:,1]
        log_threshold=threshold_for_specificity(valid.target,pva_log,.90)
        logistic_ci=patient_bootstrap_ci(test.target,pte_log,test.Patient_ID,log_threshold,args.bootstrap_reps)
        logistic_utility_ci=patient_bootstrap_official_utility(test_all,pte_log_full,log_threshold,args.bootstrap_reps)
        logistic_report={"threshold":float(log_threshold),
            "test_confidence_intervals":logistic_ci,"official_test_utility_confidence_intervals":logistic_utility_ci,
            "validation":metrics(valid.target,pva_log,log_threshold),
            "test":metrics(test.target,pte_log,log_threshold),
            "official_validation_metrics":official_utility(valid_all,pva_log_full,log_threshold),
            "official_test_metrics":official_utility(test_all,pte_log_full,log_threshold)}
        joblib.dump({"model":logistic,"scaler":scaler,"imputer":imputer,
            "features":features,"threshold":log_threshold},out/"logistic_baseline.joblib")

    model_params={"n_estimators":600,"learning_rate":.04,"num_leaves":31,
      "subsample":.85,"subsample_freq":1,"colsample_bytree":.85,"reg_lambda":2,
      "random_state":42,"n_jobs":-1,"verbosity":-1}
    tuned_path=out/"best_params.json"
    if tuned_path.exists():
        tuned=json.loads(tuned_path.read_text())
        if tuned.get("sampled_patients")==len(tr_ids|va_ids|te_ids):
            model_params.update(tuned.get("best_params",{}))
            print(f"Using Optuna parameters from {tuned_path}")
        else:
            print("Ignoring best_params.json: sampled patient count does not match this run.")
    model=lgb.LGBMClassifier(**model_params)
    model.fit(Xtr,fit.target,eval_set=[(Xva,valid.target)],
      callbacks=[lgb.early_stopping(50,verbose=False)])
    pva=model.predict_proba(Xva)[:,1]; pte=model.predict_proba(Xte)[:,1]
    pva_full=model.predict_proba(Xva_full)[:,1]; pte_full=model.predict_proba(Xte_full)[:,1]

    # Recommended operating point is chosen on validation using official utility and a 90% specificity floor.
    threshold,utility_selection=select_utility_threshold(
        valid_all,valid,pva_full,pva,specificity_floor=.90)
    test_metrics=metrics(test.target,pte,threshold)
    confidence_intervals=patient_bootstrap_ci(test.target,pte,test.Patient_ID,threshold,args.bootstrap_reps)
    threshold_90=threshold_for_specificity(valid.target,pva,.90)
    threshold_95=threshold_for_specificity(valid.target,pva,.95)
    sensitivity_report={
      "90_percent_specificity":{"validation_threshold":float(threshold_90),
        "test":metrics(test.target,pte,threshold_90)},
      "95_percent_specificity":{"validation_threshold":float(threshold_95),
        "test":metrics(test.target,pte,threshold_95)}
    }
    burden=alert_burden(test_all.Patient_ID,test_all.Hour,pte_full,threshold,test_all.SepsisLabel,~test_all.post_onset)
    event_metrics=clinical_event_metrics(test_all,pte_full,threshold)
    official_validation=official_utility(valid_all,pva_full,threshold)
    official_test=official_utility(test_all,pte_full,threshold)
    official_test_utility_ci=patient_bootstrap_official_utility(test_all,pte_full,threshold,args.bootstrap_reps)

    news_valid,news_valid_components=news2_proxy_score(valid)
    news_test,news_test_components=news2_proxy_score(test)
    news_valid_mask=news_valid.notna(); news_test_mask=news_test.notna()
    news_valid_full,news_valid_full_components=news2_proxy_score(valid_all)
    news_test_full,news_test_full_components=news2_proxy_score(test_all)
    # The ordinal score is scaled by the theoretical maximum score (17) to [0,1] only as a ranking input for the official utility evaluator.
    news_valid_full_probability=(news_valid_full/17.0).fillna(0).clip(0,1).to_numpy()
    news_test_full_probability=(news_test_full/17.0).fillna(0).clip(0,1).to_numpy()
    news2_report=None
    if news_valid_mask.any() and news_test_mask.any():
        news_threshold=threshold_for_specificity(valid.loc[news_valid_mask,"target"],
                                                  (news_valid.loc[news_valid_mask]/17.0),.90)
        news2_report={"description":"Partial NEWS2-inspired ordinal score scaled to [0,1] for ranking; consciousness/GCS unavailable and FiO2 is only an oxygen-support proxy. Not a calibrated probability.",
          "minimum_observed_components":4,"validation_coverage":float(news_valid_mask.mean()),
          "test_coverage":float(news_test_mask.mean()),
          "mean_observed_components_test":float(news_test_components.mean()),
          "threshold":float(news_threshold),
          "test":metrics(test.loc[news_test_mask,"target"],(news_test.loc[news_test_mask]/17.0),news_threshold),
          "test_confidence_intervals":patient_bootstrap_ci(test.loc[news_test_mask,"target"],(news_test.loc[news_test_mask]/17.0),test.loc[news_test_mask,"Patient_ID"],news_threshold,args.bootstrap_reps),
          "official_validation_metrics":official_utility(valid_all,news_valid_full_probability,news_threshold),
          "official_test_metrics":official_utility(test_all,news_test_full_probability,news_threshold),
          "official_test_utility_confidence_intervals":patient_bootstrap_official_utility(test_all,news_test_full_probability,news_threshold,args.bootstrap_reps)}

    report={"sampled_patients":len(tr_ids|va_ids|te_ids),"train_patients":len(tr_ids),
      "validation_patients":len(va_ids),"test_patients":len(te_ids),
      "train_pre_onset_rows":len(train),"validation_pre_onset_rows":len(valid),
      "test_pre_onset_rows":len(test),"validation_full_timeline_rows":len(valid_all),
      "test_full_timeline_rows":len(test_all),"feature_count":len(features),
      "training_rows":len(fit),"positive_training_rows":int(fit.target.sum()),
      "threshold_protocol":utility_selection,
      "test":test_metrics,"test_confidence_intervals":confidence_intervals,
      "test_sensitivity_at_specificity":sensitivity_report,
      "test_alert_burden":burden,"test_clinical_event_metrics":event_metrics,
      "official_validation_metrics":official_validation,"official_test_metrics":official_test,"official_test_utility_confidence_intervals":official_test_utility_ci,
      "logistic_regression_baseline":logistic_report,"news2_proxy_baseline":news2_report,
      "target":"inferred onset within next 6h for pre-onset rows; complete timelines retained for official PhysioNet utility"}
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    joblib.dump({"model":model,"imputer":imputer,"features":features,"threshold":threshold},out/"model.joblib")
    dashboard_fields=["Age","Gender","Unit1","Unit2","HR","MAP","Resp","O2Sat","Temp",
      "SBP","DBP","FiO2","Lactate","Creatinine","WBC","Platelets","Bilirubin_total",
      "shock_index","SpO2_FiO2_ratio","qsofa_proxy_score","sirs_proxy_score",
      "HR_delta_6h","MAP_delta_6h","Resp_delta_6h","O2Sat_delta_6h",
      "Temp_delta_6h","Lactate_delta_6h","cardiovascular_flag","respiratory_flag",
      "renal_flag","coagulation_flag","hepatic_flag","hypoperfusion_flag"]
    dashboard_fields=[c for c in dashboard_fields if c in test_all]
    pred=test_all[["Patient_ID","Hour","SepsisLabel","target","onset_hour","post_onset"]+dashboard_fields].copy()
    pred["risk_probability"]=pte_full
    pred["news2_proxy_score"]=news_test_full.to_numpy()
    pred["news2_proxy_components_observed"]=news_test_full_components.to_numpy()
    pred["alert_threshold"]=threshold
    pred["model_version"]="lightgbm_v1"
    pred.to_csv(out/"test_predictions.csv",index=False)
    baseline=test[["Patient_ID","Hour","target"]].copy()
    if logistic_report is not None:
        baseline["logistic_probability"]=pte_log
    if news2_report is not None:
        baseline["news2_proxy_probability"]=(news_test/17.0).to_numpy()
    baseline.to_csv(out/"baseline_predictions.csv",index=False)
    pd.DataFrame({"feature":features,"importance":model.feature_importances_}).sort_values(
       "importance",ascending=False).to_csv(out/"feature_importance.csv",index=False)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
