-- Load normalized clinical tables from staging.icu_hourly.
-- Run after COPY has populated the staging table and validation checks have passed.
BEGIN;

INSERT INTO clinical.patients(patient_id,age,gender)
SELECT patient_id,MAX(age),MAX(gender)
FROM staging.icu_hourly
GROUP BY patient_id
ON CONFLICT(patient_id) DO UPDATE SET
  age=EXCLUDED.age,gender=EXCLUDED.gender;

INSERT INTO clinical.icu_stays(
  patient_id,unit1_flag,unit2_flag,hosp_adm_time,icu_los_hours,sepsis_ever,sepsis_onset_hour
)
SELECT patient_id,MAX(unit1),MAX(unit2),MAX(hosp_adm_time),
       (MAX(hour)+1)::SMALLINT,
       BOOL_OR(sepsis_label=1),
       (MIN(hour) FILTER (WHERE sepsis_label=1)+6)::SMALLINT
FROM staging.icu_hourly
GROUP BY patient_id
ON CONFLICT(patient_id) DO UPDATE SET
  unit1_flag=EXCLUDED.unit1_flag,
  unit2_flag=EXCLUDED.unit2_flag,
  hosp_adm_time=EXCLUDED.hosp_adm_time,
  icu_los_hours=EXCLUDED.icu_los_hours,
  sepsis_ever=EXCLUDED.sepsis_ever,
  sepsis_onset_hour=EXCLUDED.sepsis_onset_hour;

INSERT INTO clinical.hourly_vitals(
  patient_id,icu_los_hour,hr,o2sat,temp,sbp,map,dbp,resp,etco2,fio2,ph,paco2,sao2,sepsis_label
)
SELECT patient_id,hour,hr,o2sat,temp,sbp,map,dbp,resp,etco2,fio2,ph,paco2,sao2,sepsis_label
FROM staging.icu_hourly
ON CONFLICT(patient_id,icu_los_hour) DO UPDATE SET
  hr=EXCLUDED.hr,o2sat=EXCLUDED.o2sat,temp=EXCLUDED.temp,
  sbp=EXCLUDED.sbp,map=EXCLUDED.map,dbp=EXCLUDED.dbp,resp=EXCLUDED.resp,
  etco2=EXCLUDED.etco2,fio2=EXCLUDED.fio2,ph=EXCLUDED.ph,
  paco2=EXCLUDED.paco2,sao2=EXCLUDED.sao2,sepsis_label=EXCLUDED.sepsis_label;

INSERT INTO clinical.hourly_labs(
  patient_id,icu_los_hour,base_excess,hco3,ast,bun,alkalinephos,calcium,
  chloride,creatinine,bilirubin_direct,glucose,lactate,magnesium,phosphate,
  potassium,bilirubin_total,troponin_i,hct,hgb,ptt,wbc,fibrinogen,platelets
)
SELECT patient_id,hour,base_excess,hco3,ast,bun,alkalinephos,calcium,
       chloride,creatinine,bilirubin_direct,glucose,lactate,magnesium,phosphate,
       potassium,bilirubin_total,troponin_i,hct,hgb,ptt,wbc,fibrinogen,platelets
FROM staging.icu_hourly
ON CONFLICT(patient_id,icu_los_hour) DO UPDATE SET
  base_excess=EXCLUDED.base_excess,hco3=EXCLUDED.hco3,ast=EXCLUDED.ast,
  bun=EXCLUDED.bun,alkalinephos=EXCLUDED.alkalinephos,calcium=EXCLUDED.calcium,
  chloride=EXCLUDED.chloride,creatinine=EXCLUDED.creatinine,
  bilirubin_direct=EXCLUDED.bilirubin_direct,glucose=EXCLUDED.glucose,
  lactate=EXCLUDED.lactate,magnesium=EXCLUDED.magnesium,phosphate=EXCLUDED.phosphate,
  potassium=EXCLUDED.potassium,bilirubin_total=EXCLUDED.bilirubin_total,
  troponin_i=EXCLUDED.troponin_i,hct=EXCLUDED.hct,hgb=EXCLUDED.hgb,
  ptt=EXCLUDED.ptt,wbc=EXCLUDED.wbc,fibrinogen=EXCLUDED.fibrinogen,
  platelets=EXCLUDED.platelets;

COMMIT;

-- Reconciliation checks after load:
-- SELECT COUNT(*) FROM staging.icu_hourly;
-- SELECT COUNT(*) FROM clinical.hourly_vitals;
-- SELECT COUNT(DISTINCT patient_id) FROM clinical.patients;
-- SELECT COUNT(*) FROM clinical.icu_stays WHERE sepsis_ever;
