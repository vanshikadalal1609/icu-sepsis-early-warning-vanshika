"""Generate patient-hour SHAP drivers, global F11 and patient cases F12."""
from pathlib import Path
import argparse,json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def choose_cases(pred,threshold):
    cases=[]
    septic=pred[pred.onset_hour.notna()]
    eligible=septic[(septic.risk_probability>=threshold)&(septic.Hour<septic.onset_hour)&(septic.Hour>=septic.onset_hour-6)]
    if len(eligible):
        patient=eligible.groupby("Patient_ID").Hour.min().sort_values().index[0]
        row=eligible[eligible.Patient_ID.eq(patient)].sort_values("Hour").iloc[0]
        cases.append(("True early alert",row))
    never=pred[pred.onset_hour.isna()]
    false=never[never.risk_probability>=threshold]
    if len(false):
        cases.append(("False alarm",false.sort_values("risk_probability",ascending=False).iloc[0]))
    missed_ids=set(septic.Patient_ID.unique())-set(eligible.Patient_ID.unique())
    missed=septic[septic.Patient_ID.isin(missed_ids)&(septic.Hour<septic.onset_hour)&(septic.Hour>=septic.onset_hour-6)]
    if len(missed):
        cases.append(("Missed case",missed.sort_values("risk_probability",ascending=False).iloc[0]))
    return cases

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--artifacts",default="artifacts")
    ap.add_argument("--predictions",default="artifacts/test_predictions.csv")
    ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--rows",type=int,default=2000)
    ap.add_argument("--max-alerts",type=int,default=100,
                    help="Maximum alert rows to explain; bounds memory use")
    a=ap.parse_args()
    art=Path(a.artifacts); bundle=joblib.load(art/"model.joblib")
    model,imputer,features=bundle["model"],bundle["imputer"],bundle["features"]
    threshold=float(bundle["threshold"])
    predictions=pd.read_csv(a.predictions)
    early=predictions[~predictions.post_onset.astype(bool)].copy()
    sample=early.sample(n=min(a.rows,len(early)),random_state=42).copy()
    all_alerts=early[early.risk_probability>=threshold].copy()
    # Explaining every alert can pull thousands of complete patient timelines into RAM.
    # Use a deterministic, bounded sample for the SHAP artifact instead.
    alert_sample=all_alerts.sort_values("risk_probability",ascending=False).head(a.max_alerts).copy()
    cases=choose_cases(predictions,threshold)
    case_rows=[]
    for label,row in cases:
        item=row.copy(); item["case_type"]=label; case_rows.append(item)
    selected=pd.concat([sample.assign(case_type="Global sample"),
      alert_sample.assign(case_type="Alert explanation"),pd.DataFrame(case_rows)],ignore_index=True) if case_rows else pd.concat([sample.assign(case_type="Global sample"),alert_sample.assign(case_type="Alert explanation")],ignore_index=True)
    selected=selected.drop_duplicates(["Patient_ID","Hour"],keep="last")
    wanted=set(selected.Patient_ID.unique())
    chunks=[]
    for chunk in pd.read_csv(a.data,chunksize=100000,low_memory=False):
        part=chunk[chunk.Patient_ID.isin(wanted)]
        if len(part): chunks.append(part)
    if not chunks: raise RuntimeError("No source rows found for selected patient IDs")
    raw=pd.concat(chunks,ignore_index=True)
    from sepsis_ews.cleaning import validate_frame,make_six_hour_target
    from sepsis_ews.features import engineer_features
    engineered=engineer_features(make_six_hour_target(validate_frame(raw)))
    x=selected[["Patient_ID","Hour","case_type","risk_probability","onset_hour"]].merge(
      engineered,on=["Patient_ID","Hour"],how="left",validate="one_to_one")
    X=imputer.transform(x[features])
    contribution=model.booster_.predict(X,pred_contrib=True)
    shap_values=contribution[:,:-1]
    names=np.asarray(features)
    rows=[]
    for i in range(len(x)):
        idx=np.argsort(np.abs(shap_values[i]))[-3:][::-1]
        row={"Patient_ID":int(x.iloc[i].Patient_ID),"Hour":int(x.iloc[i].Hour),
             "case_type":x.iloc[i].case_type}
        for rank,j in enumerate(idx,1):
            row[f"driver_{rank}"]=str(names[j])
            row[f"contribution_{rank}"]=float(shap_values[i,j])
        rows.append(row)
    pd.DataFrame(rows).to_csv(art/"top_drivers.csv",index=False)

    mean_abs=np.abs(shap_values).mean(axis=0)
    order=np.argsort(mean_abs)[::-1][:20]
    global_table=pd.DataFrame({"feature":names,"mean_abs_shap":mean_abs}).sort_values(
      "mean_abs_shap",ascending=False)
    global_table.to_csv(art/"shap_global.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(16,9),gridspec_kw={"width_ratios":[1,1.35]})
    top=global_table.head(20).sort_values("mean_abs_shap")
    axes[0].barh(top.feature,top.mean_abs_shap)
    axes[0].set_title("Mean |SHAP| — top 20")
    axes[0].set_xlabel("Mean absolute SHAP contribution")
    rng=np.random.default_rng(42)
    for position,j in enumerate(order[::-1]):
        values=X[:,j]; finite=np.isfinite(values)
        if finite.sum()==0: continue
        lo,hi=np.nanpercentile(values[finite],[5,95])
        scaled=np.clip((values-lo)/max(hi-lo,1e-9),0,1)
        jitter=rng.normal(0,.12,size=len(values))
        axes[1].scatter(shap_values[:,j],position+jitter,c=scaled,cmap="coolwarm",
          s=8,alpha=.55,rasterized=True)
    axes[1].set_yticks(range(len(order)),names[order[::-1]])
    axes[1].set_xlabel("SHAP value (impact on model output)")
    axes[1].set_title("SHAP beeswarm-style summary (sampled held-out hours)")
    axes[1].axvline(0,color="grey",linewidth=.8)
    fig.suptitle("F11 — Global LightGBM explanations")
    fig.tight_layout()
    figure_dir=art.parent/"reports"/"figures"; figure_dir.mkdir(parents=True,exist_ok=True)
    fig.savefig(figure_dir/"F11_shap_global.png",dpi=200,bbox_inches="tight"); plt.close(fig)

    case_indices=[i for i,label in enumerate(x.case_type) if label!="Global sample"]
    if case_indices:
      fig,axes=plt.subplots(1,len(case_indices),figsize=(6*len(case_indices),6),squeeze=False)
      case_summary=[]
      for ax,i in zip(axes.flat,case_indices):
        label=x.iloc[i].case_type
        idx=np.argsort(np.abs(shap_values[i]))[-12:][::-1]
        values=shap_values[i,idx]
        labels=names[idx]
        base=float(contribution[i,-1])
        cumulative=base
        y_positions=np.arange(len(idx))
        for y_pos,(feature,value) in enumerate(zip(labels,values)):
            left=min(cumulative,cumulative+value)
            ax.barh(y_pos,abs(value),left=left)
            ax.text(cumulative+value,y_pos,f" {value:+.2f}",va="center",fontsize=7)
            cumulative+=value
        ax.set_yticks(y_positions,labels)
        ax.invert_yaxis()
        ax.axvline(base,color="grey",linestyle=":",linewidth=.8,label=f"Base {base:.2f}")
        ax.axvline(cumulative,color="black",linestyle="--",linewidth=.8,label=f"Model output {cumulative:.2f}")
        ax.legend(fontsize=7)
        ax.set_title(f"{label} · Patient {int(x.iloc[i].Patient_ID)} · ICU hour {int(x.iloc[i].Hour)}")
        ax.set_xlabel("Cumulative SHAP contribution (raw model score)")
        case_summary.append({"case_type":label,"patient_id":int(x.iloc[i].Patient_ID),
          "hour":int(x.iloc[i].Hour),"risk_probability":float(x.iloc[i].risk_probability)});
      fig.suptitle("F12 — Patient-hour SHAP case studies (top 12 contributions)")
      fig.tight_layout(); fig.savefig(figure_dir/"F12_shap_patient_cases.png",dpi=200,bbox_inches="tight"); plt.close(fig)
    else: case_summary=[]
    (art/"shap_case_studies.json").write_text(json.dumps({
      "threshold":threshold,"cases":case_summary,
      "note":"Case types are selected from held-out patient timelines. If a case type is absent in this cohort, it is not fabricated."},indent=2))
    print(f"Wrote {len(alert_sample):,} sampled alert explanations (of {len(all_alerts):,} eligible alerts) plus sampled rows ({len(rows):,} total), F11 global SHAP and {len(case_summary)} F12 case studies.")
if __name__=="__main__": main()
