from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--artifacts',default='artifacts')
    ap.add_argument('--predictions',default='artifacts/test_predictions.csv')
    ap.add_argument('--data',default='data/raw/Dataset.csv')
    ap.add_argument('--rows',type=int,default=2000)
    a=ap.parse_args()
    bundle=joblib.load(Path(a.artifacts)/'model.joblib')
    model, imputer, features=bundle['model'],bundle['imputer'],bundle['features']
    pred=pd.read_csv(a.predictions)
    if 'post_onset' in pred: pred=pred[~pred.post_onset.astype(bool)]
    pred=pred.nlargest(a.rows,'risk_probability').sort_values(['Patient_ID','Hour'])
    # Reconstruct complete trajectories for selected patients before deriving onset and features.
    wanted=set(pred.Patient_ID.unique())
    chunks=[]
    for chunk in pd.read_csv(a.data,chunksize=100000,low_memory=False):
        part=chunk[chunk.Patient_ID.isin(wanted)]
        if len(part): chunks.append(part)
    raw=pd.concat(chunks,ignore_index=True)
    from sepsis_ews.cleaning import validate_frame, make_six_hour_target
    from sepsis_ews.features import engineer_features
    x=engineer_features(make_six_hour_target(validate_frame(raw)))
    x=x.merge(pred[['Patient_ID','Hour']],on=['Patient_ID','Hour'],how='inner')
    X=imputer.transform(x[features])
    contrib=model.booster_.predict(X,pred_contrib=True)[:,:-1]
    names=np.asarray(features)
    rows=[]
    for i in range(len(x)):
        idx=np.argsort(np.abs(contrib[i]))[-3:][::-1]
        row={'Patient_ID':int(x.iloc[i].Patient_ID),'Hour':int(x.iloc[i].Hour)}
        for rank,j in enumerate(idx,1):
            row[f'driver_{rank}']=str(names[j])
            row[f'contribution_{rank}']=float(contrib[i,j])
        rows.append(row)
    out=Path(a.artifacts)/'top_drivers.csv'
    pd.DataFrame(rows).to_csv(out,index=False)
    print(f'Wrote {len(rows)} rows to {out}')
if __name__=='__main__': main()
