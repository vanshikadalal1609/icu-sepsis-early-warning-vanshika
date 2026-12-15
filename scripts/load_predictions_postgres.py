"""Load held-out model predictions into the normalized PostgreSQL risk table."""
from pathlib import Path
from io import StringIO
import argparse, os
import pandas as pd
import psycopg
from psycopg import sql

COLUMNS=["patient_id","icu_los_hour","model_version","risk_probability",
         "alert_threshold","target","inferred_onset_hour","driver_1","driver_2","driver_3"]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--predictions",default="artifacts/test_predictions.csv")
    ap.add_argument("--database-url",default=os.getenv("DATABASE_URL"))
    ap.add_argument("--chunk-size",type=int,default=100000)
    ap.add_argument("--drivers",default="artifacts/top_drivers.csv")
    args=ap.parse_args()
    if not args.database_url: raise SystemExit("Set DATABASE_URL before loading predictions.")
    path=Path(args.predictions)
    if not path.exists(): raise FileNotFoundError(path)
    driver_path=Path(args.drivers)
    driver_frame=pd.read_csv(driver_path) if driver_path.exists() else pd.DataFrame()
    with psycopg.connect(args.database_url) as conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE tmp_risk_predictions (LIKE clinical.risk_predictions INCLUDING DEFAULTS) ON COMMIT DROP")
        copy_stmt=sql.SQL("COPY tmp_risk_predictions ({}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')").format(
            sql.SQL(",").join(map(sql.Identifier,COLUMNS)))
        total=0
        for chunk in pd.read_csv(path,chunksize=args.chunk_size,low_memory=False):
            if len(driver_frame):
                chunk=chunk.merge(driver_frame[["Patient_ID","Hour","driver_1","driver_2","driver_3"]],
                  on=["Patient_ID","Hour"],how="left",validate="one_to_one")
            mapped=chunk.rename(columns={"Patient_ID":"patient_id","Hour":"icu_los_hour",
              "onset_hour":"inferred_onset_hour"})
            for col in ["driver_1","driver_2","driver_3"]:
                if col not in mapped: mapped[col]=None
            mapped=mapped[COLUMNS]
            for col in ["patient_id","icu_los_hour","target","inferred_onset_hour"]:
                mapped[col]=pd.to_numeric(mapped[col],errors="coerce").astype("Int64")
            buffer=StringIO(); mapped.to_csv(buffer,index=False,header=True,na_rep="")
            with cur.copy(copy_stmt) as copy: copy.write(buffer.getvalue().encode("utf-8"))
            total+=len(mapped)
        cur.execute("""
          INSERT INTO clinical.risk_predictions(
            patient_id,icu_los_hour,model_version,risk_probability,alert_threshold,
            target,inferred_onset_hour,driver_1,driver_2,driver_3
          )
          SELECT patient_id,icu_los_hour,model_version,risk_probability,alert_threshold,
                 target,inferred_onset_hour,driver_1,driver_2,driver_3
          FROM tmp_risk_predictions
          ON CONFLICT(patient_id,icu_los_hour,model_version) DO UPDATE SET
            risk_probability=EXCLUDED.risk_probability,
            alert_threshold=EXCLUDED.alert_threshold,target=EXCLUDED.target,
            inferred_onset_hour=EXCLUDED.inferred_onset_hour,
            driver_1=EXCLUDED.driver_1,driver_2=EXCLUDED.driver_2,driver_3=EXCLUDED.driver_3
        """)
        print(f"Loaded or updated {total:,} held-out patient-hour predictions.")
if __name__=="__main__": main()
