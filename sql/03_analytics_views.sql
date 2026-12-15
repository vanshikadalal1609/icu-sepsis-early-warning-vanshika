-- Normalized clinical-layer BI materialized views.
CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_ward_triage AS
SELECT rp.patient_id,rp.icu_los_hour,rp.model_version,rp.risk_probability,
       rp.alert_threshold,rp.driver_1,rp.driver_2,rp.driver_3,
       p.age,p.gender,
       CASE WHEN p.gender=0 THEN 'Female' WHEN p.gender=1 THEN 'Male' ELSE 'Unknown' END AS gender_label,
       s.unit1_flag,s.unit2_flag,
       CASE WHEN s.unit1_flag=1 THEN 'MICU'
            WHEN s.unit2_flag=1 THEN 'SICU'
            ELSE 'Other / unknown' END AS icu_unit,
       v.hr,v.o2sat,v.temp,v.sbp,v.map,v.dbp,v.resp,v.fio2,
       l.lactate,l.creatinine,l.wbc,l.platelets,l.bilirubin_total,
       v.hr/NULLIF(v.sbp,0) AS shock_index,
       v.o2sat/NULLIF(v.fio2,0) AS spo2_fio2_ratio,
       CASE WHEN v.sbp IS NOT NULL AND v.resp IS NOT NULL
         THEN (CASE WHEN v.sbp<=100 THEN 1 ELSE 0 END)
            +(CASE WHEN v.resp>=22 THEN 1 ELSE 0 END) END AS qsofa_proxy_score,
       CASE WHEN v.hr IS NOT NULL AND v.temp IS NOT NULL AND v.resp IS NOT NULL
                    AND l.wbc IS NOT NULL
         THEN (CASE WHEN v.hr>90 THEN 1 ELSE 0 END)
            +(CASE WHEN v.temp<36 OR v.temp>38 THEN 1 ELSE 0 END)
            +(CASE WHEN v.resp>20 THEN 1 ELSE 0 END)
            +(CASE WHEN l.wbc<4 OR l.wbc>12 THEN 1 ELSE 0 END) END AS sirs_proxy_score,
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
       MAX(risk_probability) FILTER (
         WHERE inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour
       ) AS peak_pre_onset_risk,
       MIN(icu_los_hour) FILTER (
         WHERE risk_probability>=alert_threshold
           AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)
       ) AS first_alert_by_onset,
       MIN(icu_los_hour) FILTER (
         WHERE risk_probability>=alert_threshold
           AND inferred_onset_hour IS NOT NULL
           AND icu_los_hour<inferred_onset_hour
           AND icu_los_hour>=inferred_onset_hour-6
       ) AS first_alert_in_6h_window
FROM clinical.risk_predictions
GROUP BY patient_id,model_version;

CREATE INDEX IF NOT EXISTS idx_mv_patient_event_risk
  ON analytics.mv_patient_event_summary(model_version,peak_pre_onset_risk DESC);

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

-- Threshold performance is calculated over a 5%-95% grid from held-out predictions.
-- Threshold grid is for retrospective reporting; only validation selects the recommended threshold.
CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_threshold_performance AS
WITH thresholds AS (
  SELECT generate_series(0.05,0.95,0.05)::REAL AS threshold
), scored AS (
  SELECT r.patient_id,r.icu_los_hour,r.model_version,t.threshold,
         (r.risk_probability>=t.threshold AND
          (r.inferred_onset_hour IS NULL OR r.icu_los_hour<r.inferred_onset_hour)) AS is_alert,
         r.target,r.inferred_onset_hour,s.sepsis_ever
  FROM clinical.risk_predictions r
  JOIN clinical.icu_stays s USING(patient_id)
  CROSS JOIN thresholds t
), ordered AS (
  SELECT *,
    LAG(icu_los_hour) OVER (
      PARTITION BY patient_id,model_version,threshold ORDER BY icu_los_hour
    ) AS prior_hour,
    LAG(is_alert,1,FALSE) OVER (
      PARTITION BY patient_id,model_version,threshold ORDER BY icu_los_hour
    ) AS prior_alert
  FROM scored
), episodes AS (
  SELECT *,
    (is_alert AND (NOT prior_alert OR icu_los_hour<>prior_hour+1)) AS episode_start
  FROM ordered
), classification AS (
  SELECT model_version,threshold,
    COUNT(*) FILTER (WHERE target=1 AND is_alert
      AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)) AS tp,
    COUNT(*) FILTER (WHERE target=0 AND is_alert
      AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)) AS fp,
    COUNT(*) FILTER (WHERE target=0 AND NOT is_alert
      AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)) AS tn,
    COUNT(*) FILTER (WHERE target=1 AND NOT is_alert
      AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)) AS fn,
    COUNT(*) FILTER (WHERE target=1
      AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)) AS positive_hours,
    COUNT(*) FILTER (WHERE target=0
      AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)) AS negative_hours,
    COUNT(*)::NUMERIC/24.0 AS monitored_patient_days,
    COUNT(*) AS monitored_patient_hours,
    COUNT(*) FILTER (WHERE episode_start) AS alert_episode_starts,
    COUNT(*) FILTER (WHERE episode_start AND NOT sepsis_ever) AS never_septic_episode_starts
  FROM episodes
  GROUP BY model_version,threshold
), patient_events AS (
  SELECT model_version,threshold,patient_id,MAX(inferred_onset_hour) AS onset_hour,
    BOOL_OR(sepsis_ever) AS sepsis_ever,
    MIN(icu_los_hour) FILTER (
      WHERE is_alert AND inferred_onset_hour IS NOT NULL
        AND icu_los_hour<inferred_onset_hour
        AND icu_los_hour>=inferred_onset_hour-6
    ) AS first_alert_by_onset
  FROM scored GROUP BY model_version,threshold,patient_id
), event_summary AS (
  SELECT model_version,threshold,
    COUNT(*) FILTER (WHERE sepsis_ever) AS septic_patients,
    COUNT(*) FILTER (WHERE sepsis_ever AND first_alert_by_onset IS NOT NULL) AS detected_septic_patients,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY onset_hour-first_alert_by_onset)
      FILTER (WHERE sepsis_ever AND first_alert_by_onset IS NOT NULL) AS median_lead_time_hours,
    percentile_cont(0.25) WITHIN GROUP (ORDER BY onset_hour-first_alert_by_onset)
      FILTER (WHERE sepsis_ever AND first_alert_by_onset IS NOT NULL) AS lead_time_q1_hours,
    percentile_cont(0.75) WITHIN GROUP (ORDER BY onset_hour-first_alert_by_onset)
      FILTER (WHERE sepsis_ever AND first_alert_by_onset IS NOT NULL) AS lead_time_q3_hours
  FROM patient_events GROUP BY model_version,threshold
)
SELECT c.*,
  c.alert_episode_starts/NULLIF(c.monitored_patient_days,0) AS alert_episodes_per_patient_day,
  100.0*c.never_septic_episode_starts/NULLIF(c.alert_episode_starts,0) AS pct_episodes_in_never_septic_patients,
  e.septic_patients,e.detected_septic_patients,
  e.detected_septic_patients::NUMERIC/NULLIF(e.septic_patients,0) AS septic_patient_detection_rate,
  e.median_lead_time_hours,e.lead_time_q1_hours,e.lead_time_q3_hours,
  c.tp::NUMERIC/NULLIF(c.tp+c.fn,0) AS hourly_sensitivity,
  c.tn::NUMERIC/NULLIF(c.tn+c.fp,0) AS hourly_specificity
FROM classification c
JOIN event_summary e USING(model_version,threshold);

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

-- Long form supports an organ-system bar chart and unit-aware dashboard filtering.
CREATE MATERIALIZED VIEW IF NOT EXISTS analytics.mv_organ_flags_long AS
SELECT patient_id,icu_los_hour,model_version,organ_system,is_flagged
FROM analytics.mv_ward_triage t
CROSS JOIN LATERAL (VALUES
  ('Cardiovascular',t.cardiovascular_flag),
  ('Respiratory',t.respiratory_flag),
  ('Renal',t.renal_flag),
  ('Coagulation',t.coagulation_flag),
  ('Hepatic',t.hepatic_flag),
  ('Hypoperfusion',t.hypoperfusion_flag)
) AS flags(organ_system,is_flagged);

CREATE INDEX IF NOT EXISTS idx_mv_organ_flags_long_lookup
  ON analytics.mv_organ_flags_long(model_version,icu_los_hour,organ_system);
