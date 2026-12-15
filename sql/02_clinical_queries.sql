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
SELECT patient_id, COUNT(*) AS episode_starts
FROM episodes WHERE episode_start
GROUP BY patient_id ORDER BY episode_starts DESC;

-- 4. Observed hourly alert burden by hour.
SELECT hour, COUNT(*) FILTER (WHERE risk_probability >= alert_threshold) AS alert_patient_hours
FROM analytics.patient_hour_risk GROUP BY hour ORDER BY hour;

-- 5. Binned calibration summary (requires retrospective target labels).
SELECT width_bucket(risk_probability,0,1,10) AS risk_decile,
       COUNT(*) AS n, AVG(risk_probability) AS mean_predicted,
       AVG(target::numeric) AS observed_event_rate
FROM analytics.patient_hour_risk WHERE target IS NOT NULL
GROUP BY risk_decile ORDER BY risk_decile;

-- 6. Threshold tradeoff from stored scores/labels.
SELECT alert_threshold, COUNT(*) FILTER (WHERE risk_probability >= alert_threshold) AS flagged_rows,
       AVG(target::numeric) AS prevalence
FROM analytics.patient_hour_risk WHERE target IS NOT NULL
GROUP BY alert_threshold ORDER BY alert_threshold;
