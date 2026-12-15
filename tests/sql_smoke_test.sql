\set ON_ERROR_STOP on

\i sql/01_schema.sql

INSERT INTO staging.icu_hourly(
  patient_id,hour,sepsis_label,age,gender,unit1,unit2,
  hr,o2sat,temp,sbp,map,dbp,resp,fio2,lactate,creatinine,wbc,platelets,bilirubin_total
) VALUES
  (100,0,0,66,0,1,0,88,96,37.1,118,82,70,18,.30,1.0,1.0,8.0,220,0.8),
  (100,1,1,66,0,1,0,96,94,37.8,108,72,64,21,.35,1.8,1.2,10.0,190,1.0),
  (100,2,1,66,0,1,0,104,92,38.2,98,66,58,24,.40,2.4,1.5,13.0,150,1.5),
  (101,0,0,54,1,0,1,72,98,36.8,126,88,76,16,.21,.8,.9,7.0,240,.6),
  (101,1,0,54,1,0,1,74,98,36.9,124,86,74,16,.21,.9,.9,7.2,238,.6),
  (101,2,0,54,1,0,1,76,97,37.0,122,84,72,17,.21,.9,.9,7.4,235,.6);

\i sql/02_load.sql

INSERT INTO clinical.risk_predictions(
  patient_id,icu_los_hour,model_version,risk_probability,alert_threshold,
  target,inferred_onset_hour
)
SELECT v.patient_id,v.icu_los_hour,'smoke_test',
  CASE WHEN v.patient_id=100 AND v.icu_los_hour IN (1,2) THEN .90 ELSE .10 END,
  .50,
  CASE WHEN s.sepsis_onset_hour IS NOT NULL
        AND v.icu_los_hour<s.sepsis_onset_hour
        AND v.icu_los_hour>=s.sepsis_onset_hour-6 THEN 1 ELSE 0 END,
  s.sepsis_onset_hour
FROM clinical.hourly_vitals v
JOIN clinical.icu_stays s USING(patient_id);

\i sql/03_analytics_views.sql
\i sql/04_refresh_views.sql

DO $$
BEGIN
  IF (SELECT COUNT(*) FROM clinical.patients) <> 2 THEN
    RAISE EXCEPTION 'Patient normalization smoke test failed';
  END IF;
  IF (SELECT COUNT(*) FROM analytics.mv_ward_triage) <> 6 THEN
    RAISE EXCEPTION 'Ward triage view smoke test failed';
  END IF;
  IF (SELECT COUNT(*) FROM analytics.mv_patient_event_summary) <> 2 THEN
    RAISE EXCEPTION 'Patient event summary smoke test failed';
  END IF;
  IF (SELECT COUNT(*) FROM analytics.mv_organ_flags_long) <> 36 THEN
    RAISE EXCEPTION 'Organ flags long view smoke test failed';
  END IF;
  IF NOT EXISTS (
    SELECT 1 FROM analytics.mv_threshold_performance
    WHERE model_version='smoke_test' AND threshold=.5
  ) THEN
    RAISE EXCEPTION 'Threshold performance view smoke test failed';
  END IF;
END $$;

SELECT 'PostgreSQL schema, normalized load and analytics-view smoke test passed' AS result;
