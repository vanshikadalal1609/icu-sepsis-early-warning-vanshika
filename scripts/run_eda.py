"""PRD-aligned biomedical EDA figures F1-F6 from validated raw patient-hour data."""
from pathlib import Path
import argparse, json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from sepsis_ews.cleaning import validate_frame, make_six_hour_target, PHYSIOLOGICAL_RANGES

VITALS=["HR","MAP","Resp","Temp","O2Sat","Lactate"]
LABS=["BaseExcess","HCO3","FiO2","pH","PaCO2","SaO2","AST","BUN","Alkalinephos","Calcium","Chloride",
      "Creatinine","Bilirubin_direct","Glucose","Lactate","Magnesium",
      "Phosphate","Potassium","Bilirubin_total","TroponinI","Hct","Hgb",
      "PTT","WBC","Fibrinogen","Platelets"]
EXCLUDE={"Unnamed: 0","Patient_ID","Hour","SepsisLabel"}

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)

def artifact_audit(raw):
    counts={}
    for col,(low,high) in PHYSIOLOGICAL_RANGES.items():
        if col not in raw: continue
        value=pd.to_numeric(raw[col],errors="coerce")
        if col=="FiO2":
            value=value.copy()
            value.loc[value>1]/=100
        counts[col]=int((value.notna() & ~value.between(low,high)).sum())
    return counts

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--output",default="reports/figures")
    args=ap.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.data,low_memory=False)
    raw=raw.sort_values(["Patient_ID","Hour"],kind="mergesort")
    d=validate_frame(raw)
    labeled=make_six_hour_target(d)
    patient=labeled.groupby("Patient_ID",sort=False).agg(
      hours=("Hour","size"),septic=("SepsisLabel","max"),
      first_hour=("Hour","min"),last_hour=("Hour","max"),
      onset_hour=("onset_hour","first"))
    summary={"rows":int(len(raw)),"patients":int(raw.Patient_ID.nunique()),
      "septic_patients":int(patient.septic.sum()),
      "nonseptic_patients":int((patient.septic==0).sum()),
      "label_positive_hours":int(raw.SepsisLabel.sum()),
      "positive_hour_prevalence":float(raw.SepsisLabel.mean()),
      "median_hours_per_patient":float(patient.hours.median()),
      "p90_hours_per_patient":float(patient.hours.quantile(.90)),
      "duplicate_patient_hour_rows":int(raw.duplicated(["Patient_ID","Hour"]).sum()),
      "artifact_values_removed_by_variable":artifact_audit(raw)}
    if "FiO2" in raw:
      fio=pd.to_numeric(raw.FiO2,errors="coerce")
      summary["fio2_raw_values_gt_1"]=int((fio>1).sum())
      summary["fio2_raw_max"]=float(fio.max()) if fio.notna().any() else None
    (out.parent/"eda_summary.json").write_text(json.dumps(summary,indent=2,default=float))

    # F1 — patient and patient-hour class imbalance.
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    patient_counts=[summary["nonseptic_patients"],summary["septic_patients"]]
    axes[0].bar(["Never septic","Septic"],patient_counts)
    axes[0].set_title("Patient-level class balance")
    axes[0].set_ylabel("Patients")
    for i,v in enumerate(patient_counts): axes[0].text(i,v,f"{v:,}\n{v/sum(patient_counts):.1%}",ha="center",va="bottom")
    hour_counts=[int((raw.SepsisLabel==0).sum()),int((raw.SepsisLabel==1).sum())]
    axes[1].bar(["Negative","Positive"],hour_counts)
    axes[1].set_yscale("log"); axes[1].set_title("Patient-hour class balance (log scale)")
    axes[1].set_ylabel("Patient-hours")
    for i,v in enumerate(hour_counts): axes[1].text(i,v,f"{v:,}\n{v/sum(hour_counts):.2%}",ha="center",va="bottom")
    save(fig,out/"F1_class_imbalance.png")

    # F2 — raw observed measurements, aligned on inferred onset and random control hour.
    septic=labeled[labeled.onset_hour.notna()].copy()
    septic["relative_hour"]=septic.Hour-septic.onset_hour
    septic=septic[septic.relative_hour.between(-12,0)]
    never=labeled[labeled.onset_hour.isna()].copy()
    rng=np.random.default_rng(42)
    pseudo=never.groupby("Patient_ID",sort=False).Hour.transform(
      lambda x: rng.choice(x.to_numpy()))
    never["relative_hour"]=never.Hour-pseudo
    never=never[never.relative_hour.between(-12,0)]
    fig,axes=plt.subplots(2,3,figsize=(17,9),sharex=True)
    for ax,col in zip(axes.flat,VITALS):
      if col not in labeled: ax.set_visible(False); continue
      q=septic.groupby("relative_hour")[col].agg(
        median="median",q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75))
      ax.fill_between(q.index,q.q25,q.q75,alpha=.2,label="Septic IQR")
      ax.plot(q.index,q["median"],label="Septic median",linewidth=2)
      control=never.groupby("relative_hour")[col].median()
      ax.plot(control.index,control.values,label="Never-septic random-hour median",linestyle="--")
      ax.axvline(-6,linestyle=":",color="grey",label="6 h target")
      ax.set_title(col); ax.set_xlabel("Hours relative to onset / pseudo-onset")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("F2 — Raw physiological trajectories before inferred sepsis onset")
    save(fig,out/"F2_pre_onset_trajectories.png")

    # F3 — lab-ordering missingness by relative onset hour plus never-septic reference.
    labs=[c for c in LABS if c in labeled]
    heat=[]
    for col in labs:
      row=[]
      for hour in range(-24,1):
        subset=labeled[(labeled.onset_hour.notna()) &
                       ((labeled.Hour-labeled.onset_hour)==hour)]
        row.append(float(subset[col].notna().mean()) if len(subset) else np.nan)
      subset=labeled[labeled.onset_hour.isna()]
      row.append(float(subset[col].notna().mean()) if len(subset) else np.nan)
      heat.append(row)
    if labs:
      matrix=pd.DataFrame(heat,index=labs,columns=[str(x) for x in range(-24,1)]+["Never septic"])
      fig,ax=plt.subplots(figsize=(17,max(7,len(labs)*.34)))
      sns.heatmap(matrix,ax=ax,cmap="viridis",vmin=0,vmax=1,
        cbar_kws={"label":"Fraction of patient-hours measured"})
      ax.set_title("F3 — Laboratory ordering / measurement missingness")
      ax.set_xlabel("Hours relative to inferred onset (plus never-septic reference)")
      ax.set_ylabel("Laboratory variable")
      save(fig,out/"F3_lab_missingness_heatmap.png")

    # F4 — Spearman correlations of core vitals and key labs.
    corr_cols=[c for c in dict.fromkeys(VITALS+LABS) if c in d]
    corr=d[corr_cols].sample(n=min(200000,len(d)),random_state=42).corr(method="spearman")
    mask=np.triu(np.ones_like(corr,dtype=bool))
    fig,ax=plt.subplots(figsize=(14,11))
    sns.heatmap(corr,mask=mask,cmap="vlag",center=0,vmin=-1,vmax=1,
      square=True,ax=ax,cbar_kws={"label":"Spearman correlation"})
    ax.set_title("F4 — Spearman correlation of vital signs and key laboratory values")
    save(fig,out/"F4_physiological_correlation.png")

    # F5 — inferred onset ICU hour distribution and positive-label rate by hour/unit flag.
    onset=patient.loc[patient.septic.eq(1),"onset_hour"].dropna()
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    axes[0].hist(onset,bins=40)
    axes[0].set_title("Inferred sepsis onset ICU hour"); axes[0].set_xlabel("ICU hour")
    unit=labeled.copy()
    if "Unit1" in unit and "Unit2" in unit:
      unit["unit_group"]=np.select([unit.Unit1.eq(1),unit.Unit2.eq(1)],
        ["MICU (Unit1=1)","SICU (Unit2=1)"],default="Other / unknown")
    else: unit["unit_group"]="All patients"
    unit=unit[unit.Hour.between(0,72)]
    pivot=unit.pivot_table(index="unit_group",columns="Hour",values="SepsisLabel",aggfunc="mean")
    sns.heatmap(pivot,ax=axes[1],cmap="magma",vmin=0,
      cbar_kws={"label":"Positive-label fraction"})
    axes[1].set_title("Positive-label rate by ICU hour and unit flag")
    axes[1].set_xlabel("ICU hour (0–72)"); axes[1].set_ylabel("Unit group")
    save(fig,out/"F5_temporal_onset_distribution.png")

    # F6 — auditable values removed by the configured plausibility validator.
    removed=summary["artifact_values_removed_by_variable"]
    counts=pd.Series(removed).sort_values()
    fig,ax=plt.subplots(figsize=(10,max(5,len(counts)*.28)))
    counts.plot(kind="barh",ax=ax)
    ax.set_title("F6 — Values flagged outside configured plausibility bounds")
    ax.set_xlabel("Raw values converted to missing")
    ax.set_ylabel("Variable")
    save(fig,out/"F6_artifact_report.png")

    print(json.dumps(summary,indent=2,default=float))
if __name__=="__main__": main()
