"""Descriptive subgroup performance audit on the held-out prediction cohort.

This is a screening analysis, not a causal fairness assessment. Small groups and
measurement/workflow differences can make subgroup estimates unstable.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

def subgroup_bootstrap_ci(frame,threshold,n_boot=200,seed=42):
    """Patient-cluster percentile intervals for AUROC and sensitivity."""
    ids=frame.Patient_ID.unique()
    rows={pid:ix for pid,ix in frame.groupby("Patient_ID",sort=False).indices.items()}
    y=frame.target.to_numpy(dtype=int); p=frame.risk_probability.to_numpy(dtype=float)
    rng=np.random.default_rng(seed); aucs=[]; sensitivities=[]
    for _ in range(n_boot):
        draw=rng.choice(ids,size=len(ids),replace=True)
        ix=np.concatenate([rows[pid] for pid in draw])
        yy=y[ix]; pp=p[ix]; predicted=pp>=threshold
        if len(np.unique(yy))==2: aucs.append(float(roc_auc_score(yy,pp)))
        positive=yy==1
        if positive.sum(): sensitivities.append(float(predicted[positive].mean()))
    def interval(values):
        return {"lower_95":float(np.percentile(values,2.5)),
                "upper_95":float(np.percentile(values,97.5))} if values else {"lower_95":None,"upper_95":None}
    return {"auroc":interval(aucs),"sensitivity":interval(sensitivities),
            "replicates":int(n_boot),"method":"patient-cluster percentile bootstrap"}

def subgroup_metrics(frame, threshold, bootstrap_reps=200):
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
        "auroc":float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        "confidence_intervals":subgroup_bootstrap_ci(frame,threshold,bootstrap_reps),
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
    ap.add_argument("--bootstrap-reps",type=int,default=200)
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
    # Predictions already carry dashboard demographics when available. Merge only
    # columns absent from predictions to avoid Gender_x/Gender_y suffix collisions.
    demographic_fields=["Age","Gender","Unit1","Unit2"]
    missing_fields=[name for name in demographic_fields if name not in pred.columns]
    if missing_fields:
        lookup=demographics[["Patient_ID"]+missing_fields]
        scored=pred.merge(lookup,on="Patient_ID",how="left",validate="many_to_one")
    else:
        scored=pred.copy()
    for name in demographic_fields:
        if name not in scored.columns:
            scored[name]=np.nan
    scored["gender_label"]=np.select([pd.to_numeric(scored.Gender,errors="coerce").eq(0),
      pd.to_numeric(scored.Gender,errors="coerce").eq(1)],["Female","Male"],default="Unknown")
    scored["age_group"]=pd.cut(pd.to_numeric(scored.Age,errors="coerce"),
        bins=[-np.inf,40,60,75,np.inf],labels=["<40","40-60","60-75",">75"])
    scored["icu_unit"]=np.select([
      pd.to_numeric(scored.Unit1,errors="coerce").eq(1),
      pd.to_numeric(scored.Unit2,errors="coerce").eq(1)],
      ["MICU","SICU"],default="Other / unknown")
    report={"threshold":threshold,
      "interpretation":"Descriptive held-out subgroup metrics; not causal fairness evidence. Review sample sizes and missingness.",
      "by_gender":{},"by_age_group":{},"by_unit1_flag":{},"by_unit2_flag":{},"by_icu_unit":{}}
    for field,key in [("gender_label","by_gender"),("age_group","by_age_group"),
                      ("Unit1","by_unit1_flag"),("Unit2","by_unit2_flag"),
                      ("icu_unit","by_icu_unit")]:
        for group,part in scored.groupby(field,dropna=False,observed=True):
            report[key][str(group)]=subgroup_metrics(part,threshold,a.bootstrap_reps)
    report["missing_demographics_patients"]=int(scored.loc[scored.Age.isna() | scored.Gender.isna(),"Patient_ID"].nunique())
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(report,indent=2,default=str))
    lines=["# Held-out Subgroup Performance Audit","",
      f"Threshold: {threshold:.4f}","",
      "Descriptive screening only; this is not causal fairness evidence or clinical validation.","",
      "Metrics are computed on held-out pre-onset patient-hours. Group sample sizes and prevalence should be reviewed before comparing rates.",""]
    for section,title in [("by_age_group","Age group"),("by_gender","Gender"),
                          ("by_icu_unit","ICU unit")]:
        lines += [f"## {title}","","| Group | Patients | Patient-hours | Prevalence | AUROC (95% CI) | Sensitivity (95% CI) | PR-AUC | Specificity | Precision |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for group,values in report[section].items():
            def pct(value):
                return "n/a" if value is None else f"{value:.3f}"
            auc_ci=values["confidence_intervals"]["auroc"]
            sens_ci=values["confidence_intervals"]["sensitivity"]
            auc_text=f"{pct(values['auroc'])} ({pct(auc_ci['lower_95'])}–{pct(auc_ci['upper_95'])})"
            sens_text=f"{pct(values['sensitivity'])} ({pct(sens_ci['lower_95'])}–{pct(sens_ci['upper_95'])})"
            lines.append(f"| {group} | {values['patients']} | {values['patient_hours']} | {pct(values['event_prevalence'])} | {auc_text} | {sens_text} | {pct(values['pr_auc'])} | {pct(values['specificity'])} | {pct(values['precision'])} |")
        lines.append("")
    lines += [f"Patients with missing age or gender: {report['missing_demographics_patients']}",""]
    md_path=Path(a.markdown_output); md_path.parent.mkdir(parents=True,exist_ok=True)
    md_path.write_text("\n".join(lines))
    # F13 — AUROC and sensitivity with patient-cluster 95% CIs by age, gender and ICU unit.
    plot_rows=[]
    for section,title in [("by_age_group","Age"),("by_gender","Gender"),
                          ("by_icu_unit","ICU unit")]:
        for group,values in report[section].items():
            ci=values["confidence_intervals"]
            plot_rows.append({"label":f"{title}: {group} (n={values['patients']})",
              "auroc":values["auroc"],"auroc_lo":ci["auroc"]["lower_95"],
              "auroc_hi":ci["auroc"]["upper_95"],
              "sensitivity":values["sensitivity"],
              "sens_lo":ci["sensitivity"]["lower_95"],"sens_hi":ci["sensitivity"]["upper_95"]})
    chart=pd.DataFrame(plot_rows).dropna(subset=["auroc","auroc_lo","auroc_hi","sensitivity","sens_lo","sens_hi"])
    if len(chart):
        chart=chart.sort_values("auroc")
        fig,axes=plt.subplots(1,2,figsize=(15,max(5,.42*len(chart))))
        y=np.arange(len(chart))
        axes[0].errorbar(chart.auroc,y,
          xerr=[chart.auroc-chart.auroc_lo,chart.auroc_hi-chart.auroc],
          fmt="o",capsize=3)
        axes[0].axvline(.5,linestyle=":",color="grey")
        axes[0].set_yticks(y,chart.label); axes[0].set_xlim(0,1)
        axes[0].set_xlabel("AUROC (95% patient-bootstrap CI)")
        axes[0].set_title("Discrimination by subgroup")
        axes[1].errorbar(chart.sensitivity,y,
          xerr=[chart.sensitivity-chart.sens_lo,chart.sens_hi-chart.sensitivity],
          fmt="o",capsize=3)
        axes[1].set_yticks(y,chart.label); axes[1].set_xlim(0,1)
        axes[1].set_xlabel("Sensitivity (95% patient-bootstrap CI)")
        axes[1].set_title("Sensitivity by subgroup")
        fig.suptitle("F13 — Held-out subgroup performance; descriptive fairness screening")
        fig.tight_layout()
        figure_dir=Path("reports/figures"); figure_dir.mkdir(parents=True,exist_ok=True)
        fig.savefig(figure_dir/"F13_subgroup_performance.png",dpi=200,bbox_inches="tight")
        plt.close(fig)
    print(json.dumps(report,indent=2,default=str))
if __name__=="__main__": main()
