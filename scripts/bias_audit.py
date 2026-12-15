"""Descriptive subgroup performance audit on the held-out prediction cohort.

This is a screening analysis, not a causal fairness assessment. Small groups and
measurement/workflow differences can make subgroup estimates unstable.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

def subgroup_metrics(frame, threshold):
    y=frame.target.to_numpy(dtype=int)
    p=frame.risk_probability.to_numpy(dtype=float)
    pred=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {
        "patients":int(frame.Patient_ID.nunique()),"patient_hours":int(len(frame)),
        "event_prevalence":float(y.mean()) if len(y) else None,
        "pr_auc":float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
        "sensitivity":float(tp/(tp+fn)) if tp+fn else None,
        "specificity":float(tn/(tn+fp)) if tn+fp else None,
        "precision":float(tp/(tp+fp)) if tp+fp else None,
        "true_positives":int(tp),"false_positives":int(fp),
        "true_negatives":int(tn),"false_negatives":int(fn)
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--predictions",default="artifacts/test_predictions.csv")
    ap.add_argument("--metrics",default="artifacts/metrics.json")
    ap.add_argument("--output",default="reports/subgroup_audit.json")
    ap.add_argument("--markdown-output",default="reports/bias_audit.md")
    a=ap.parse_args()
    pred=pd.read_csv(a.predictions)
    if "post_onset" in pred: pred=pred[~pred.post_onset.astype(bool)].copy()
    if pred.empty: raise ValueError("Prediction file is empty")
    metrics_file=Path(a.metrics)
    if metrics_file.exists():
        model_metrics=json.loads(metrics_file.read_text())
        threshold=float(model_metrics.get("test",{}).get("threshold",0.5))
    else:
        threshold=0.5
    # Read only patient-level demographic columns; never expose row-level identifiers in report.
    cols={"Patient_ID","Age","Gender","Unit1","Unit2"}
    chunks=[]
    for chunk in pd.read_csv(a.data,usecols=lambda c:c in cols,chunksize=200000,low_memory=False):
        chunks.append(chunk.drop_duplicates("Patient_ID",keep="first"))
    demographics=pd.concat(chunks,ignore_index=True).drop_duplicates("Patient_ID",keep="first")
    scored=pred.merge(demographics,on="Patient_ID",how="left",validate="many_to_one")
    scored["age_group"]=pd.cut(pd.to_numeric(scored.Age,errors="coerce"),
        bins=[-np.inf,40,60,75,np.inf],labels=["<40","40-60","60-75",">75"])
    report={"threshold":threshold,
      "interpretation":"Descriptive held-out subgroup metrics; not causal fairness evidence. Review sample sizes and missingness.",
      "by_gender":{},"by_age_group":{},"by_unit1_flag":{},"by_unit2_flag":{}}
    for field,key in [("Gender","by_gender"),("age_group","by_age_group"),
                      ("Unit1","by_unit1_flag"),("Unit2","by_unit2_flag")]:
        for group,part in scored.groupby(field,dropna=False,observed=True):
            report[key][str(group)]=subgroup_metrics(part,threshold)
    report["missing_demographics_patients"]=int(scored.loc[scored.Age.isna() | scored.Gender.isna(),"Patient_ID"].nunique())
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(report,indent=2,default=str))
    lines=["# Held-out Subgroup Performance Audit","",
      f"Threshold: {threshold:.4f}","",
      "Descriptive screening only; this is not causal fairness evidence or clinical validation.","",
      "Metrics are computed on held-out pre-onset patient-hours. Group sample sizes and prevalence should be reviewed before comparing rates.",""]
    for section,title in [("by_age_group","Age group"),("by_gender","Gender"),
                          ("by_unit1_flag","Unit1 flag"),("by_unit2_flag","Unit2 flag")]:
        lines += [f"## {title}","","| Group | Patients | Patient-hours | Prevalence | PR-AUC | Sensitivity | Specificity | Precision |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for group,values in report[section].items():
            def pct(value):
                return "n/a" if value is None else f"{value:.3f}"
            lines.append(f"| {group} | {values['patients']} | {values['patient_hours']} | {pct(values['event_prevalence'])} | {pct(values['pr_auc'])} | {pct(values['sensitivity'])} | {pct(values['specificity'])} | {pct(values['precision'])} |")
        lines.append("")
    lines += [f"Patients with missing age or gender: {report['missing_demographics_patients']}",""]
    md_path=Path(a.markdown_output); md_path.parent.mkdir(parents=True,exist_ok=True)
    md_path.write_text("\\n".join(lines))
    print(json.dumps(report,indent=2,default=str))
if __name__=="__main__": main()
