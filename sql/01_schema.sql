CREATE SCHEMA IF NOT EXISTS staging;
CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS staging.icu_hourly (
  patient_id BIGINT NOT NULL,
  hour SMALLINT NOT NULL,
  hr REAL, o2sat REAL, temp REAL, sbp REAL, map REAL, dbp REAL, resp REAL,
  fio2 REAL, lactate REAL, creatinine REAL, wbc REAL, platelets REAL,
  age REAL, gender SMALLINT, sepsis_label SMALLINT NOT NULL CHECK (sepsis_label IN (0,1)),
  PRIMARY KEY (patient_id, hour)
);
CREATE INDEX IF NOT EXISTS idx_icu_hourly_hour ON staging.icu_hourly(hour);
CREATE TABLE IF NOT EXISTS analytics.patient_hour_risk (
  patient_id BIGINT NOT NULL,
  hour SMALLINT NOT NULL,
  risk_probability REAL NOT NULL CHECK (risk_probability BETWEEN 0 AND 1),
  alert_threshold REAL NOT NULL CHECK (alert_threshold BETWEEN 0 AND 1),
  target SMALLINT,
  model_version TEXT NOT NULL,
  scored_at TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (patient_id, hour, model_version)
);
CREATE INDEX IF NOT EXISTS idx_risk_hour_probability
  ON analytics.patient_hour_risk(hour, risk_probability DESC);
