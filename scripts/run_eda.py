from pathlib import Path
import argparse, json
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--output",default="reports/figures"); args=ap.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.data,low_memory=False)
    summary={"rows":int(len(df)),"patients":int(df.Patient_ID.nunique()),
      "septic_patients":int(df.loc[df.SepsisLabel.eq(1),"Patient_ID"].nunique()),
      "label_positive_hours":int(df.SepsisLabel.sum()),
      "median_hours_per_patient":float(df.groupby("Patient_ID").size().median()),
      "missing_fraction":df.drop(columns=["Patient_ID","Hour","SepsisLabel"],errors="ignore").isna().mean().sort_values(ascending=False).to_dict()}
    (out.parent/"eda_summary.json").write_text(json.dumps(summary,indent=2))
    density=1-df.drop(columns=["Patient_ID","Hour","SepsisLabel"],errors="ignore").isna().mean()
    density.sort_values().plot(kind="barh",figsize=(10,12),title="Measurement completeness by variable")
    plt.xlabel("Fraction of hourly records observed"); plt.tight_layout(); plt.savefig(out/"measurement_completeness.png",dpi=160); plt.close()
    hourly=df.groupby("Hour").SepsisLabel.mean()
    hourly.plot(figsize=(10,4),title="Positive SepsisLabel fraction by ICU hour")
    plt.ylabel("Positive-label fraction"); plt.tight_layout(); plt.savefig(out/"label_by_hour.png",dpi=160); plt.close()
    print(json.dumps({k:v for k,v in summary.items() if k!="missing_fraction"},indent=2))
if __name__=="__main__": main()
