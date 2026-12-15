"""Chunked CSV-to-PostgreSQL loader for the PhysioNet ICU cohort."""
from pathlib import Path
import argparse
import os
from io import StringIO
import pandas as pd
import psycopg
from psycopg import sql

from sepsis_ews.cleaning import validate_frame

COLUMN_MAP={
 "Patient_ID":"patient_id","Hour":"hour","HR":"hr","O2Sat":"o2sat","Temp":"temp",
 "SBP":"sbp","MAP":"map","DBP":"dbp","Resp":"resp","EtCO2":"etco2",
 "BaseExcess":"base_excess","HCO3":"hco3","FiO2":"fio2","pH":"ph","PaCO2":"paco2",
 "SaO2":"sao2","AST":"ast","BUN":"bun","Alkalinephos":"alkalinephos",
 "Calcium":"calcium","Chloride":"chloride","Creatinine":"creatinine",
 "Bilirubin_direct":"bilirubin_direct","Glucose":"glucose","Lactate":"lactate",
 "Magnesium":"magnesium","Phosphate":"phosphate","Potassium":"potassium",
 "Bilirubin_total":"bilirubin_total","TroponinI":"troponin_i","Hct":"hct",
 "Hgb":"hgb","PTT":"ptt","WBC":"wbc","Fibrinogen":"fibrinogen",
 "Platelets":"platelets","Age":"age","Gender":"gender","Unit1":"unit1",
 "Unit2":"unit2","HospAdmTime":"hosp_adm_time","ICULOS":"iculos",
 "SepsisLabel":"sepsis_label"
}
TARGET_COLUMNS=list(COLUMN_MAP.values())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="data/raw/Dataset.csv")
    parser.add_argument("--chunk-size",type=int,default=100000)
    parser.add_argument("--database-url",default=os.getenv("DATABASE_URL"))
    parser.add_argument("--schema-sql",default="sql/01_schema.sql")
    parser.add_argument("--load-sql",default="sql/02_load.sql")
    args=parser.parse_args()
    if not args.database_url:
        raise SystemExit("Set DATABASE_URL, e.g. postgresql://user:password@localhost:5432/icu_warehouse")
    data_path=Path(args.data)
    if not data_path.exists(): raise FileNotFoundError(data_path)

    with psycopg.connect(args.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(Path(args.schema_sql).read_text())
            cur.execute("TRUNCATE staging.icu_hourly")
            copy_stmt=sql.SQL(
                "COPY staging.icu_hourly ({}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')"
            ).format(sql.SQL(",").join(map(sql.Identifier,TARGET_COLUMNS)))
            total=0
            for chunk_number,chunk in enumerate(pd.read_csv(data_path,chunksize=args.chunk_size,low_memory=False),1):
                missing=set(COLUMN_MAP)-set(chunk.columns)
                if missing:
                    raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
                clean=validate_frame(chunk)
                clean=clean.rename(columns=COLUMN_MAP)[TARGET_COLUMNS]
                for integer_col in ["patient_id","hour","sepsis_label","gender","unit1","unit2"]:
                    clean[integer_col]=clean[integer_col].astype("Int64")
                buffer=StringIO()
                clean.to_csv(buffer,index=False,header=True,na_rep="")
                with cur.copy(copy_stmt) as copy:
                    copy.write(buffer.getvalue().encode("utf-8"))
                total+=len(clean)
                print(f"Loaded chunk {chunk_number}: {len(clean):,} rows (total {total:,})")
            cur.execute(Path(args.load_sql).read_text())
            cur.execute("SELECT COUNT(*),COUNT(DISTINCT patient_id) FROM staging.icu_hourly")
            staging_rows,patients=cur.fetchone()
            cur.execute("SELECT COUNT(*) FROM clinical.hourly_vitals")
            clinical_rows=cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM clinical.hourly_labs")
            lab_rows=cur.fetchone()[0]
            if staging_rows!=clinical_rows or staging_rows!=lab_rows:
                raise RuntimeError(f"Reconciliation failed: staging={staging_rows}, vitals={clinical_rows}, labs={lab_rows}")
            print(f"Load complete: {staging_rows:,} patient-hours, {patients:,} patients; vitals and labs reconciled.")
if __name__=="__main__": main()
