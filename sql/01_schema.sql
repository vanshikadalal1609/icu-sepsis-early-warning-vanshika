CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS analytics;

-- One row per de-identified patient-hour from the PhysioNet 2019 training cohort.
-- Source columns are mapped to snake_case. No PaO2 field exists in the supplied CSV.
CREATE TABLE IF NOT EXISTS staging.icu_hourly (
  patient_id BIGINT NOT NULL,
  hour SMALLINT NOT NULL,
  hr REAL, o2sat REAL, temp REAL, sbp REAL, map REAL, dbp REAL, resp REAL,
  etco2 REAL, base_excess REAL, hco3 REAL, fio2 REAL, ph REAL, paco2 REAL,
  sao2 REAL, ast REAL, bun REAL, alkalinephos REAL, calcium REAL, chloride REAL,
  creatinine REAL, bilirubin_direct REAL, glucose REAL, lactate REAL, magnesium REAL,
  phosphate REAL, potassium REAL, bilirubin_total REAL, troponini REAL, hct REAL,
  hgb REAL, ptt REAL, wbc REAL, fibrinogen REAL, platelets REAL,
  age REAL, gender SMALLINT, unit1 SMALLINT, unit2 SMALLINT,
  hosp_adm_time REAL, iculos REAL,
  sepsis_label SMALLINT NOT NULL CHECK (sepsis_label IN (0,1)),
  PRIMARY KEY (patient_id, hour)
);

CREATE INDEX IF NOT EXISTS idx_icu_hourly_hour
  ON staging.icu_hourly(hour);
CREATE INDEX IF NOT EXISTS idx_icu_hourly_sepsis
  ON staging.icu_hourly(sepsis_label, patient_id);

CREATE TABLE IF NOT EXISTS analytics.patient_hour_risk (
  patient_id BIGINT NOT NULL,
  hour SMALLINT NOT NULL,
  risk_probability REAL NOT NULL CHECK (risk_probability BETWEEN 0 AND 1),
  alert_threshold REAL NOT NULL CHECK (alert_threshold BETWEEN 0 AND 1),
  target SMALLINT CHECK (target IN (0,1)),
  inferred_onset_hour SMALLINT, -- retrospective evaluation metadata; never a model input
  model_version TEXT NOT NULL,
  scored_at TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (patient_id, hour, model_version)
);

CREATE INDEX IF NOT EXISTS idx_risk_hour_probability
  ON analytics.patient_hour_risk(hour, risk_probability DESC);
CREATE INDEX IF NOT EXISTS idx_risk_patient_hour
  ON analytics.patient_hour_risk(patient_id, hour);
