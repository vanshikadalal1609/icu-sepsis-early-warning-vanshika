-- 1. Highest-risk held-out patient-hours at a selected ICU length-of-stay hour.
SELECT patient_id,icu_los_hour,model_version,risk_probability
FROM clinical.risk_predictions
WHERE icu_los_hour=:los_hour AND risk_probability>=alert_threshold
ORDER BY risk_probability DESC;

-- 2. Patient-level peak risk and first alert before inferred onset.
SELECT patient_id,model_version,MAX(risk_probability) AS peak_risk,
       MIN(icu_los_hour) FILTER (
         WHERE risk_probability>=alert_threshold
           AND inferred_onset_hour IS NOT NULL
           AND icu_los_hour<inferred_onset_hour
           AND icu_los_hour>=inferred_onset_hour-6
       ) AS first_alert_by_onset
FROM clinical.risk_predictions
GROUP BY patient_id,model_version
ORDER BY peak_risk DESC;

-- 3. Alert episode starts. A missing-hour gap starts a new episode.
WITH ordered AS (
 SELECT patient_id,model_version,icu_los_hour,
        risk_probability>=alert_threshold AS is_alert,
        LAG(icu_los_hour) OVER (
          PARTITION BY patient_id,model_version ORDER BY icu_los_hour
        ) AS prior_hour,
        LAG(risk_probability>=alert_threshold,1,FALSE) OVER (
          PARTITION BY patient_id,model_version ORDER BY icu_los_hour
        ) AS prior_alert
 FROM clinical.risk_predictions
 WHERE inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour
), episodes AS (
 SELECT *, (is_alert AND (NOT prior_alert OR icu_los_hour<>prior_hour+1)) AS episode_start
 FROM ordered
)
SELECT patient_id,model_version,COUNT(*) AS episode_starts
FROM episodes WHERE episode_start
GROUP BY patient_id,model_version ORDER BY episode_starts DESC;

-- 4. Alert burden by ICU length-of-stay hour and model.
SELECT model_version,icu_los_hour,
       COUNT(*) FILTER (WHERE risk_probability>=alert_threshold\n         AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)) AS alert_patient_hours,
       COUNT(DISTINCT patient_id) AS patients_observed
FROM clinical.risk_predictions
GROUP BY model_version,icu_los_hour ORDER BY model_version,icu_los_hour;

-- 5. Binned calibration summary on pre-onset rows only.
SELECT width_bucket(risk_probability,0,1,10) AS risk_decile,
       COUNT(*) AS n,AVG(risk_probability) AS mean_predicted,
       AVG(target::numeric) AS observed_event_rate
FROM clinical.risk_predictions
WHERE target IS NOT NULL
  AND (inferred_onset_hour IS NULL OR icu_los_hour<inferred_onset_hour)
GROUP BY risk_decile ORDER BY risk_decile;

-- 6. Retrospective threshold tradeoff grid; do not use test rows to select thresholds.
WITH thresholds AS (
  SELECT generate_series(0.01,0.99,0.01)::REAL AS threshold
), scored AS (
  SELECT t.threshold,r.target,(r.risk_probability>=t.threshold) AS flagged
  FROM clinical.risk_predictions r CROSS JOIN thresholds t
  WHERE r.target IS NOT NULL
    AND (r.inferred_onset_hour IS NULL OR r.icu_los_hour<r.inferred_onset_hour)
)
SELECT threshold,
       COUNT(*) FILTER (WHERE flagged) AS flagged_patient_hours,
       COUNT(*) FILTER (WHERE flagged AND target=1) AS true_positive_hours,
       COUNT(*) FILTER (WHERE flagged AND target=0) AS false_positive_hours,
       COUNT(*) FILTER (WHERE NOT flagged AND target=0) AS true_negative_hours,
       COUNT(*) FILTER (WHERE NOT flagged AND target=1) AS false_negative_hours
FROM scored GROUP BY threshold ORDER BY threshold;

-- 7. Patient-level detection and lead time inside the six-hour prediction window.
WITH patient_events AS (
  SELECT patient_id,model_version,
         MAX(inferred_onset_hour) AS inferred_onset_hour,
         MIN(icu_los_hour) FILTER (
           WHERE risk_probability>=alert_threshold
             AND inferred_onset_hour IS NOT NULL
             AND icu_los_hour<inferred_onset_hour
             AND icu_los_hour>=inferred_onset_hour-6
         ) AS first_alert_by_onset
  FROM clinical.risk_predictions
  GROUP BY patient_id,model_version
)
SELECT model_version,
       COUNT(*) FILTER (WHERE inferred_onset_hour IS NOT NULL) AS septic_patients,
       COUNT(*) FILTER (WHERE inferred_onset_hour IS NOT NULL AND first_alert_by_onset IS NOT NULL) AS detected_septic_patients,
       COUNT(*) FILTER (WHERE inferred_onset_hour IS NOT NULL AND first_alert_by_onset IS NOT NULL)::numeric
         / NULLIF(COUNT(*) FILTER (WHERE inferred_onset_hour IS NOT NULL),0) AS patient_detection_rate,
       AVG((inferred_onset_hour-first_alert_by_onset)::numeric)
         FILTER (WHERE first_alert_by_onset IS NOT NULL AND inferred_onset_hour IS NOT NULL) AS mean_lead_time_hours
FROM patient_events GROUP BY model_version;
