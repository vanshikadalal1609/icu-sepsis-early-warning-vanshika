CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.patient_summary AS
SELECT patient_id, model_version, COUNT(*) AS observed_hours,
       MAX(risk_probability) AS peak_risk,
       AVG(risk_probability) AS mean_risk,
       COUNT(*) FILTER (WHERE risk_probability >= alert_threshold) AS alert_hours,
       MAX(target) AS ever_positive
FROM analytics.patient_hour_risk
GROUP BY patient_id, model_version;

CREATE INDEX IF NOT EXISTS idx_patient_summary_peak
  ON analytics.patient_summary(model_version, peak_risk DESC);

CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.hourly_census AS
SELECT model_version, hour, COUNT(DISTINCT patient_id) AS patients,
       COUNT(*) FILTER (WHERE risk_probability >= alert_threshold) AS flagged_patient_hours,
       AVG(risk_probability) AS mean_risk
FROM analytics.patient_hour_risk
GROUP BY model_version, hour;

CREATE INDEX IF NOT EXISTS idx_hourly_census_model_hour
  ON analytics.hourly_census(model_version, hour);

-- Refresh after loading new predictions:
-- REFRESH MATERIALIZED VIEW analytics.patient_summary;
-- REFRESH MATERIALIZED VIEW analytics.hourly_census;
