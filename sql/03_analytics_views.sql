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

-- Normalized clinical-layer BI materialized views.
CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_ward_triage AS
SELECT rp.patient_id,rp.icu_los_hour,rp.model_version,rp.risk_probability,
       rp.alert_threshold,p.age,p.gender,s.unit1_flag,s.unit2_flag,
       v.hr,v.o2sat,v.temp,v.sbp,v.map,v.dbp,v.resp,v.fio2,
       l.lactate,l.creatinine,l.wbc,l.platelets,l.bilirubin_total,
       (v.map<65 OR v.sbp<90) AS cardiovascular_flag,
       (v.o2sat<90 OR v.fio2>=0.40) AS respiratory_flag,
       (l.creatinine>2.0) AS renal_flag,
       (l.platelets<100) AS coagulation_flag,
       (l.bilirubin_total>2.0) AS hepatic_flag,
       (l.lactate>2.0) AS hypoperfusion_flag
FROM clinical.risk_predictions rp
JOIN clinical.patients p USING(patient_id)
JOIN clinical.icu_stays s USING(patient_id)
JOIN clinical.hourly_vitals v USING(patient_id,icu_los_hour)
LEFT JOIN clinical.hourly_labs l USING(patient_id,icu_los_hour)
WHERE rp.icu_los_hour < COALESCE(rp.inferred_onset_hour,32767);

CREATE INDEX IF NOT EXISTS idx_mv_ward_triage_rank
  ON analytics.mv_ward_triage(model_version,icu_los_hour,risk_probability DESC);

CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_patient_event_summary AS
SELECT patient_id,model_version,MAX(inferred_onset_hour) AS inferred_onset_hour,
       MAX(risk_probability) AS peak_risk,
       MIN(icu_los_hour) FILTER (
         WHERE risk_probability>=alert_threshold
           AND (inferred_onset_hour IS NULL OR icu_los_hour<=inferred_onset_hour)
       ) AS first_alert_by_onset
FROM clinical.risk_predictions
GROUP BY patient_id,model_version;

CREATE INDEX IF NOT EXISTS idx_mv_patient_event_risk
  ON analytics.mv_patient_event_summary(model_version,peak_risk DESC);

CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_organ_system_flags AS
SELECT patient_id,icu_los_hour,model_version,
       (map<65 OR sbp<90) AS cardiovascular_flag,
       (o2sat<90 OR fio2>=0.40) AS respiratory_flag,
       (creatinine>2.0) AS renal_flag,
       (platelets<100) AS coagulation_flag,
       (bilirubin_total>2.0) AS hepatic_flag,
       (lactate>2.0) AS hypoperfusion_flag
FROM analytics.mv_ward_triage;

CREATE INDEX IF NOT EXISTS idx_mv_organ_flags_hour
  ON analytics.mv_organ_system_flags(model_version,icu_los_hour);

CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_threshold_performance AS
SELECT model_version,alert_threshold,
       COUNT(*) FILTER (WHERE target=1 AND risk_probability>=alert_threshold) AS tp,
       COUNT(*) FILTER (WHERE target=0 AND risk_probability>=alert_threshold) AS fp,
       COUNT(*) FILTER (WHERE target=0 AND risk_probability<alert_threshold) AS tn,
       COUNT(*) FILTER (WHERE target=1 AND risk_probability<alert_threshold) AS fn,
       COUNT(*) FILTER (WHERE target=1) AS positive_hours,
       COUNT(*) FILTER (WHERE target=0) AS negative_hours
FROM clinical.risk_predictions
WHERE target IS NOT NULL
  AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)
GROUP BY model_version,alert_threshold;

CREATE INDEX IF NOT EXISTS idx_mv_threshold_model
  ON analytics.mv_threshold_performance(model_version,alert_threshold);

CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_hourly_census AS
SELECT model_version,icu_los_hour,COUNT(DISTINCT patient_id) AS patients,
       COUNT(*) FILTER (WHERE risk_probability>=alert_threshold) AS flagged_patient_hours,
       AVG(risk_probability) AS mean_risk
FROM analytics.mv_ward_triage
GROUP BY model_version,icu_los_hour;

CREATE INDEX IF NOT EXISTS idx_mv_hourly_census_model_hour
  ON analytics.mv_hourly_census(model_version,icu_los_hour);

-- Refresh all normalized clinical BI views after reloading data or predictions:
-- REFRESH MATERIALIZED VIEW analytics.mv_ward_triage;
-- REFRESH MATERIALIZED VIEW analytics.mv_patient_event_summary;
-- REFRESH MATERIALIZED VIEW analytics.mv_organ_system_flags;
-- REFRESH MATERIALIZED VIEW analytics.mv_threshold_performance;
-- REFRESH MATERIALIZED VIEW analytics.mv_hourly_census;
