import argparse, json
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="data/raw/Dataset.csv")
    ap.add_argument("--predictions",default="artifacts/test_predictions.csv")
    ap.add_argument("--output",default="reports/subgroup_audit.json"); a=ap.parse_args()
    # Demographic audit is descriptive on source cohort and is not a causal fairness assessment.
    cols=["Patient_ID","Age","Gender","SepsisLabel"]
    d=pd.read_csv(a.data,usecols=lambda c:c in cols,low_memory=False)
    p=d.groupby("Patient_ID").agg(Age=("Age","first"),Gender=("Gender","first"),
       septic=("SepsisLabel","max")).reset_index()
    p["age_group"]=pd.cut(p.Age,[-1,40,60,75,120],labels=["<40","40-60","60-75",">75"])
    report={}
    for field in ["Gender","age_group"]:
        report[field]=p.groupby(field,observed=False).septic.agg(["count","sum","mean"]).fillna(0).to_dict("index")
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(report,indent=2,default=str))
    print(json.dumps(report,indent=2,default=str))
if __name__=="__main__": main()
