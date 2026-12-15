"""Memory-bounded Optuna tuning with StratifiedGroupKFold on training patients only."""
from pathlib import Path
import argparse, json, gc
import numpy as np
import pandas as pd
import optuna
import lightgbm as lgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from train_and_score import sample_patients
from sepsis_ews.cleaning import validate_frame, make_six_hour_target
from sepsis_ews.features import engineer_features
from sepsis_ews.splitting import split_patient_ids

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--output",default="artifacts")
    ap.add_argument("--patients",type=int,default=15000)
    ap.add_argument("--tuning-patients",type=int,default=5000,
                    help="Patient subset drawn only from the training partition for CV")
    ap.add_argument("--trials",type=int,default=10)
    ap.add_argument("--max-train-rows",type=int,default=100000)
    ap.add_argument("--folds",type=int,default=3)
    args=ap.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)

    raw=validate_frame(sample_patients(args.data,args.patients,42))
    d=engineer_features(make_six_hour_target(raw))
    del raw; gc.collect()
    sampled_patient_count=int(d.Patient_ID.nunique())
    patient_summary=d.groupby("Patient_ID").SepsisLabel.max().rename("septic").reset_index()
    train_ids,_,_=split_patient_ids(patient_summary)
    training_patients=patient_summary[patient_summary.Patient_ID.isin(train_ids)]
    training_partition_patient_count=int(len(training_patients))
    n=min(args.tuning_patients,len(training_patients))
    tuning_ids,_=train_test_split(training_patients.Patient_ID,train_size=n,
      random_state=42,stratify=training_patients.septic)
    train=d[d.Patient_ID.isin(set(tuning_ids)) & ~d.post_onset].reset_index(drop=True)
    del d,patient_summary,training_patients; gc.collect()
    features=[c for c in train.columns if c not in {
        "Patient_ID","Hour","SepsisLabel","target","onset_hour","post_onset"}]
    y=train.target.to_numpy(dtype=int)
    groups=train.Patient_ID.to_numpy()
    feature_frame=train[features]
    cv=StratifiedGroupKFold(n_splits=args.folds,shuffle=True,random_state=42)

    def objective(trial):
        params={
          "n_estimators":trial.suggest_int("n_estimators",350,900,step=50),
          "learning_rate":trial.suggest_float("learning_rate",.015,.10,log=True),
          "num_leaves":trial.suggest_int("num_leaves",15,63),
          "max_depth":trial.suggest_categorical("max_depth",[-1,5,7,9,12]),
          "min_child_samples":trial.suggest_int("min_child_samples",20,120),
          "subsample":trial.suggest_float("subsample",.70,1.0),
          "subsample_freq":1,
          "colsample_bytree":trial.suggest_float("colsample_bytree",.70,1.0),
          "reg_lambda":trial.suggest_float("reg_lambda",1e-3,20.0,log=True),
          "reg_alpha":trial.suggest_float("reg_alpha",1e-4,5.0,log=True),
          "scale_pos_weight":trial.suggest_float("scale_pos_weight",1.0,15.0,log=True),
          "random_state":42,"n_jobs":-1,"verbosity":-1
        }
        fold_scores=[]
        for fold,(train_idx,val_idx) in enumerate(cv.split(feature_frame,y,groups),1):
            fold_train=train.iloc[train_idx]
            fold_valid=train.iloc[val_idx]
            pos=fold_train[fold_train.target==1]
            neg=fold_train[fold_train.target==0]
            neg_cap=max(len(pos),args.max_train_rows-len(pos))
            if len(neg)>neg_cap: neg=neg.sample(n=neg_cap,random_state=42+fold)
            fit=pd.concat([pos,neg]).sample(frac=1,random_state=42+fold)
            imputer=SimpleImputer(strategy="median",keep_empty_features=True)
            x_fit=imputer.fit_transform(fit[features]).astype(np.float32,copy=False)
            x_valid=imputer.transform(fold_valid[features]).astype(np.float32,copy=False)
            model=lgb.LGBMClassifier(**params)
            model.fit(x_fit,fit.target,eval_set=[(x_valid,fold_valid.target)],
              callbacks=[lgb.early_stopping(50,verbose=False)])
            prediction=model.predict_proba(x_valid)[:,1]
            score=average_precision_score(fold_valid.target,prediction)
            fold_scores.append(float(score))
            trial.report(float(np.mean(fold_scores)),step=fold)
            del fold_train,fold_valid,pos,neg,fit,imputer,x_fit,x_valid,model,prediction
            gc.collect()
            if trial.should_prune(): raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    study=optuna.create_study(direction="maximize",
      sampler=optuna.samplers.TPESampler(seed=42),
      pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
    study.optimize(objective,n_trials=args.trials,show_progress_bar=True,gc_after_trial=True)
    result={"best_cv_pr_auc":float(study.best_value),"best_params":study.best_params,
      "trials":int(args.trials),"folds":int(args.folds),
      "sampled_patients":sampled_patient_count,
      "training_partition_patients":training_partition_patient_count,
      "tuning_patients":int(train.Patient_ID.nunique()),
      "patient_split":"same seeded patient-level train/validation/test split as train_and_score.py; Optuna sees only a stratified subset of training patients",
      "cv":"StratifiedGroupKFold; patient_id is the group; fold-local float32 imputation and negative downsampling"}
    (out/"best_params.json").write_text(json.dumps(result,indent=2))
    study.trials_dataframe().to_csv(out/"optuna_trials.csv",index=False)
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
