-- Refresh after loading/reloading staging data or model predictions.
REFRESH MATERIALIZED VIEW analytics.patient_summary;
REFRESH MATERIALIZED VIEW analytics.hourly_census;
REFRESH MATERIALIZED VIEW analytics.mv_ward_triage;
REFRESH MATERIALIZED VIEW analytics.mv_patient_event_summary;
REFRESH MATERIALIZED VIEW analytics.mv_organ_system_flags;
REFRESH MATERIALIZED VIEW analytics.mv_threshold_performance;
REFRESH MATERIALIZED VIEW analytics.mv_hourly_census;
