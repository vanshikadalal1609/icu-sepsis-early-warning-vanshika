-- 1. Highest-risk patient-hours at a selected census hour.
SELECT patient_id, hour, risk_probability
FROM analytics.patient_hour_risk
WHERE hour = :census_hour AND risk_probability >= :threshold
ORDER BY risk_probability DESC;

-- 2. Patient-level peak risk over the observed stay.
SELECT patient_id, MAX(risk_probability) AS peak_risk
FROM analytics.patient_hour_risk GROUP BY patient_id ORDER BY peak_risk DESC;

-- 3. Alert episode starts. A missing-hour gap begins a new episode.
WITH ordered AS (
 SELECT patient_id, hour, model_version, risk_probability >= alert_threshold AS is_alert,
        LAG(hour) OVER (PARTITION BY patient_id, model_version ORDER BY hour) AS prior_hour,
        LAG(risk_probability >= alert_threshold,1,FALSE)
          OVER (PARTITION BY patient_id, model_version ORDER BY hour) AS prior_alert
 FROM analytics.patient_hour_risk
), episodes AS (
 SELECT *, (is_alert AND (NOT prior_alert OR hour <> prior_hour + 1)) AS episode_start
 FROM ordered
)
SELECT patient_id, model_version, COUNT(*) AS episode_starts
FROM episodes WHERE episode_start
GROUP BY patient_id, model_version ORDER BY episode_starts DESC;

-- 4. Observed hourly alert burden by hour.
SELECT hour, COUNT(*) FILTER (WHERE risk_probability >= alert_threshold) AS alert_patient_hours
FROM analytics.patient_hour_risk GROUP BY hour ORDER BY hour;

-- 5. Binned calibration summary (requires retrospective target labels).
SELECT width_bucket(risk_probability,0,1,10) AS risk_decile,
       COUNT(*) AS n, AVG(risk_probability) AS mean_predicted,
       AVG(target::numeric) AS observed_event_rate
FROM analytics.patient_hour_risk WHERE target IS NOT NULL
GROUP BY risk_decile ORDER BY risk_decile;

-- 6. Retrospective threshold tradeoff grid (evaluation only; never use test rows to select a production threshold).
WITH thresholds AS (
  SELECT generate_series(0.01,0.99,0.01)::REAL AS threshold
), scored AS (
  SELECT t.threshold, r.target, (r.risk_probability >= t.threshold) AS flagged
  FROM analytics.patient_hour_risk r CROSS JOIN thresholds t
  WHERE r.target IS NOT NULL
)
SELECT threshold,
       COUNT(*) FILTER (WHERE flagged) AS flagged_patient_hours,
       COUNT(*) FILTER (WHERE flagged AND target=1) AS true_positive_hours,
       COUNT(*) FILTER (WHERE flagged AND target=0) AS false_positive_hours,
       COUNT(*) FILTER (WHERE NOT flagged AND target=0) AS true_negative_hours,
       COUNT(*) FILTER (WHERE NOT flagged AND target=1) AS false_negative_hours,
       AVG(target::numeric) AS event_prevalence
FROM scored GROUP BY threshold ORDER BY threshold;

-- 7. Patient-level event detection and lead time (retrospective evaluation only).
WITH patient_events AS (
  SELECT patient_id, model_version,
         MAX(inferred_onset_hour) AS inferred_onset_hour,
         MIN(hour) FILTER (
           WHERE target=1 AND risk_probability >= alert_threshold
         ) AS first_alert_in_six_hour_window
  FROM analytics.patient_hour_risk
  GROUP BY patient_id, model_version
)
SELECT model_version,
       COUNT(*) FILTER (WHERE inferred_onset_hour IS NOT NULL) AS septic_patients,
       COUNT(*) FILTER (
         WHERE inferred_onset_hour IS NOT NULL
           AND first_alert_in_six_hour_window IS NOT NULL
       ) AS detected_septic_patients,
       COUNT(*) FILTER (
         WHERE inferred_onset_hour IS NOT NULL
           AND first_alert_in_six_hour_window IS NOT NULL
       )::numeric / NULLIF(COUNT(*) FILTER (WHERE inferred_onset_hour IS NOT NULL),0) AS patient_detection_rate,
       AVG((inferred_onset_hour-first_alert_in_six_hour_window)::numeric) FILTER (
         WHERE first_alert_in_six_hour_window IS NOT NULL
       ) AS mean_lead_time_hours
FROM patient_events
GROUP BY model_version;
