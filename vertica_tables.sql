-- New Vertica tables for the rebuilt pipeline (column names = CSV headers).
-- Run once with vsql. Change the names here and in config.py if you prefer others.

CREATE TABLE IF NOT EXISTS EVENTS.AGG_FEATURES_WEB_SPEC_FEAT_V2 (
    window_start              TIMESTAMP,
    fromnumber                VARCHAR(64),
    sendername                VARCHAR(256),
    sms_count                 INT,
    unique_countries          INT,
    sender_avg                FLOAT,
    sender_std                FLOAT,
    zscore                    FLOAT,
    prev_sms_count            INT,
    growth_rate               FLOAT,          -- NULL when is_new = 1
    is_new                    INT,            -- 1 = no SMS in the previous 3h
    rolling7_mean             FLOAT,
    rolling7_std              FLOAT,
    rolling7_growth_rate      FLOAT,
    new_foreign_country_count INT,
    htr_flag                  INT,
    hour_of_day               INT,
    is_night                  INT,
    day_of_week               INT,            -- 0 = Sunday ... 5 = Friday, 6 = Saturday
    is_weekend                INT,
    htr_countries             VARCHAR(2000),  -- 'Chad|Somalia'
    growth_driver_country     VARCHAR(256)
);

CREATE TABLE IF NOT EXISTS EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2 AS
SELECT * FROM EVENTS.AGG_FEATURES_WEB_SPEC_FEAT_V2 WHERE 1 = 0;

ALTER TABLE EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2 ADD COLUMN anomaly_score FLOAT;   -- higher = more anomalous
ALTER TABLE EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2 ADD COLUMN is_anomaly INT;
ALTER TABLE EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2 ADD COLUMN rule_hit INT;         -- growth > 150% or HTR
ALTER TABLE EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2 ADD COLUMN priority VARCHAR(10); -- HIGH/MEDIUM/LOW/NORMAL
ALTER TABLE EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2 ADD COLUMN model_version VARCHAR(64);
ALTER TABLE EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2 ADD COLUMN run_ts TIMESTAMP;
