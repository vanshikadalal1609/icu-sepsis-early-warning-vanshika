"""Generate reproducible cohort EDA figures and a machine-readable summary."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ID_COLS=["Unnamed: 0","Patient_ID","Hour","SepsisLabel"]
VITALS=["HR","O2Sat","Temp","SBP","MAP","DBP","Resp"]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--output",default="reports/figures")
    args=ap.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.data,low_memory=False)
    values=df.drop(columns=ID_COLS,errors="ignore")
    patient=df.groupby("Patient_ID",sort=False).agg(
        hours=("Hour","size"),septic=("SepsisLabel","max"),
        first_hour=("Hour","min"),last_hour=("Hour","max"))
    missing=values.isna().mean().sort_values(ascending=False)
    summary={
        "rows":int(len(df)),"patients":int(df.Patient_ID.nunique()),
        "septic_patients":int(patient.septic.sum()),
        "nonseptic_patients":int((patient.septic==0).sum()),
        "label_positive_hours":int(df.SepsisLabel.sum()),
        "positive_hour_prevalence":float(df.SepsisLabel.mean()),
        "median_hours_per_patient":float(patient.hours.median()),
        "p90_hours_per_patient":float(patient.hours.quantile(.90)),
        "duplicate_patient_hour_rows":int(df.duplicated(["Patient_ID","Hour"]).sum()),
        "missing_fraction":missing.to_dict(),
    }
    if "FiO2" in df:
        fio=pd.to_numeric(df.FiO2,errors="coerce")
        summary["fio2_raw_values_gt_1"]=int((fio>1).sum())
        summary["fio2_raw_max"]=float(fio.max()) if fio.notna().any() else None
    (out.parent/"eda_summary.json").write_text(json.dumps(summary,indent=2,default=float))

    # Figure 1: measurement completeness.
    (1-missing).sort_values().plot(kind="barh",figsize=(10,12),
        title="Measurement completeness by variable")
    plt.xlabel("Fraction of hourly records observed"); plt.tight_layout()
    plt.savefig(out/"measurement_completeness.png",dpi=160); plt.close()

    # Figure 2: ICU stay duration distribution.
    patient.hours.clip(upper=200).plot(kind="hist",bins=40,figsize=(9,4),
        title="Distribution of observed ICU hours per patient (capped at 200)")
    plt.xlabel("Observed hourly records per patient"); plt.tight_layout()
    plt.savefig(out/"patient_stay_length.png",dpi=160); plt.close()

    # Figure 3: positive-label fraction over ICU length of stay.
    hourly=df.groupby("Hour").SepsisLabel.agg(["mean","sum","count"])
    ax=hourly["mean"].plot(figsize=(10,4),title="Positive SepsisLabel fraction by ICU hour")
    ax.set_ylabel("Positive-label fraction"); ax.set_xlabel("Hour since ICU admission")
    plt.tight_layout(); plt.savefig(out/"label_by_hour.png",dpi=160); plt.close()

    # Figure 4: distributions of core vital signs (independent panels).
    cols=[c for c in VITALS if c in df]
    if cols:
        fig,axes=plt.subplots(len(cols),1,figsize=(9,2.1*len(cols)))
        axes=np.atleast_1d(axes)
        for ax,col in zip(axes,cols):
            sample=df[col].dropna()
            if len(sample)>100000: sample=sample.sample(100000,random_state=42)
            ax.hist(sample,bins=50)
            ax.set_title(col); ax.set_ylabel("Hourly rows")
        fig.tight_layout(); fig.savefig(out/"vital_distributions.png",dpi=160); plt.close(fig)

    # Figure 5: patient-level sepsis prevalence by care unit, where unit flags exist.
    unit_cols=[c for c in ["Unit1","Unit2"] if c in df]
    if unit_cols:
        units=df.groupby("Patient_ID")[unit_cols+["SepsisLabel"]].first()
        unit_rates={}
        for col in unit_cols:
            grouped=units.groupby(col,dropna=False).SepsisLabel.agg(["count","mean"]).to_dict("index")
            unit_rates[col]={str(level):{"count":int(row["count"]),"mean":float(row["mean"])}
                             for level,row in grouped.items()}
        summary["sepsis_prevalence_by_unit_flag"]=unit_rates
        (out.parent/"eda_summary.json").write_text(json.dumps(summary,indent=2,default=float))
        rates=[]
        for col in unit_cols:
            for level,row in units.groupby(col,dropna=False).SepsisLabel.agg(["count","mean"]).iterrows():
                rates.append({"unit_flag":col,"level":str(level),"patients":int(row["count"]),"sepsis_prevalence":float(row["mean"])})
        if rates:
            chart=pd.DataFrame(rates)
            chart["group"]=chart.unit_flag+"="+chart.level
            chart.set_index("group").sepsis_prevalence.plot(kind="bar",figsize=(8,4),
                title="Patient-level sepsis prevalence by unit flag")
            plt.ylabel("Sepsis prevalence"); plt.tight_layout()
            plt.savefig(out/"sepsis_by_unit_flag.png",dpi=160); plt.close()

    print(json.dumps({k:v for k,v in summary.items() if k!="missing_fraction"},indent=2,default=float))
if __name__=="__main__": main()
