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

-- Normalized clinical warehouse layer required for downstream BI.
CREATE SCHEMA IF NOT EXISTS clinical;

CREATE TABLE IF NOT EXISTS clinical.patients (
  patient_id BIGINT PRIMARY KEY,
  age REAL,
  gender SMALLINT
);

CREATE TABLE IF NOT EXISTS clinical.icu_stays (
  patient_id BIGINT PRIMARY KEY REFERENCES clinical.patients(patient_id),
  unit1_flag SMALLINT,
  unit2_flag SMALLINT,
  hosp_adm_time REAL,
  icu_los_hours SMALLINT NOT NULL,
  sepsis_ever BOOLEAN NOT NULL,
  sepsis_onset_hour SMALLINT
);

CREATE TABLE IF NOT EXISTS clinical.hourly_vitals (
  patient_id BIGINT NOT NULL REFERENCES clinical.icu_stays(patient_id),
  icu_los_hour SMALLINT NOT NULL,
  hr REAL, o2sat REAL, temp REAL, sbp REAL, map REAL, dbp REAL, resp REAL,
  etco2 REAL, fio2 REAL, ph REAL, paco2 REAL, sao2 REAL,
  sepsis_label SMALLINT NOT NULL CHECK (sepsis_label IN (0,1)),
  PRIMARY KEY (patient_id, icu_los_hour)
);

CREATE TABLE IF NOT EXISTS clinical.hourly_labs (
  patient_id BIGINT NOT NULL,
  icu_los_hour SMALLINT NOT NULL,
  base_excess REAL, hco3 REAL, ast REAL, bun REAL, alkalinephos REAL,
  calcium REAL, chloride REAL, creatinine REAL, bilirubin_direct REAL,
  glucose REAL, lactate REAL, magnesium REAL, phosphate REAL, potassium REAL,
  bilirubin_total REAL, troponini REAL, hct REAL, hgb REAL, ptt REAL,
  wbc REAL, fibrinogen REAL, platelets REAL,
  PRIMARY KEY (patient_id, icu_los_hour),
  FOREIGN KEY (patient_id, icu_los_hour)
    REFERENCES clinical.hourly_vitals(patient_id, icu_los_hour)
);

CREATE TABLE IF NOT EXISTS clinical.risk_predictions (
  patient_id BIGINT NOT NULL,
  icu_los_hour SMALLINT NOT NULL,
  model_version TEXT NOT NULL,
  risk_probability REAL NOT NULL CHECK (risk_probability BETWEEN 0 AND 1),
  alert_threshold REAL NOT NULL CHECK (alert_threshold BETWEEN 0 AND 1),
  target SMALLINT CHECK (target IN (0,1)),
  inferred_onset_hour SMALLINT, -- retrospective evaluation metadata only
  driver_1 TEXT, driver_2 TEXT, driver_3 TEXT,
  scored_at TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (patient_id, icu_los_hour, model_version),
  FOREIGN KEY (patient_id, icu_los_hour)
    REFERENCES clinical.hourly_vitals(patient_id, icu_los_hour)
);

CREATE INDEX IF NOT EXISTS idx_hourly_vitals_hour
  ON clinical.hourly_vitals(icu_los_hour);
CREATE INDEX IF NOT EXISTS idx_hourly_vitals_sepsis
  ON clinical.hourly_vitals(sepsis_label, patient_id);
CREATE INDEX IF NOT EXISTS idx_hourly_labs_lactate
  ON clinical.hourly_labs(lactate) WHERE lactate IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_risk_predictions_hour_probability
  ON clinical.risk_predictions(model_version, icu_los_hour, risk_probability DESC);
