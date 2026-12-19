# Web2SMS anomaly detection (v2)

Simple pipeline: one plain script per step, all settings in `config.py`.

| Step | File |
|---|---|
| 1-2 extract + cleansing | your existing scripts (not here) |
| 3 read + aggregate per day (DuckDB) | `aggregate.py` |
| 4 stats + features | `features.py` |
| 5 / 9 insert into Vertica | `vertica.py` (or your own loader, set `LOAD_TO_VERTICA = False`) |
| 6-8 train, save, score, export | `model.py` |
| business validation | `validate.py` |
| Flow A, every 3 months | `run_train.sh` -> `train.py` |
| Flow B, every 4 hours | `run_predict.sh` -> `predict.py` |

## Install (Python 3.6.8)
```
pip3 install --user -r requirements.txt
mkdir -p /data_tableau/Anomaly_Detection/web2sms/pipeline_v2/{code,logs}
cp *.py *.sh /data_tableau/Anomaly_Detection/web2sms/pipeline_v2/code/
vsql ... -f vertica_tables.sql          # once
python3 tests/test_pipeline.py          # synthetic end-to-end test, no Vertica
./run_train.sh --start 2026-09-28 --end 2026-12-18    # first training
crontab -e                              # paste crontab.txt
```

## How each feature is defined
Grain: FromNumber + SenderName per fixed 3h window (00-03, 03-06, ... 21-24).

- `sms_count`, `unique_countries`: sum of SMS and distinct countries in the window.
- `sender_avg`, `sender_std`: mean / std of `sms_count` for this FromNumber+SenderName over
  the training period (saved at training, reused by predict). Empty for senders not seen in training.
- `zscore` = (sms_count - sender_avg) / sender_std, 0 when std is 0 or unknown.
- `growth_rate` = (sms_count - previous 3h) / previous 3h. 2.0 = +200 %.
- `is_new` = 1 when the previous 3h had no SMS (brand-new or returning sender).
  `growth_rate` is then empty (the model sees 0 plus `is_new = 1`).
- `rolling7_mean`, `rolling7_std`: same 3h window over the previous 7 days (today excluded = shift 1 day).
- `rolling7_growth_rate` = (sms_count - rolling7_mean) / rolling7_mean.
- `new_foreign_country_count`: countries this SenderName (all its FromNumbers) never sent to
  before, over all history. 0 in the sender's very first window.
- `htr_flag`, `htr_countries`: exact match of the country to the HTR Excel, names joined with `|`.
- `growth_driver_country`: when growth_rate > 150 %, the country with the most SMS in this window.
- `hour_of_day`, `is_night` (00:00-06:00), `day_of_week`, `is_weekend` (Friday, Saturday).

## Add or remove a feature
1. Add / delete one line in `FEATURES` in `features.py` (name + SQL expression).
2. Add / remove the name in `MODEL_FEATURES` in `config.py` if the model should use it.
3. Add the column to the Vertica tables, then retrain.

## Outputs (in `pipeline_v2/output/`)
- `features_*.csv` -> agg feature table, `results_*.csv` -> results table.
- `results`: `anomaly_score` (higher = more anomalous), `is_anomaly`, `rule_hit`
  (growth > 150 % or HTR), `priority`: HIGH = model + rule, MEDIUM = model only, LOW = rule only.
- `validation_*.csv`: business validation (see `validate.py`), `review_*.csv`: top 50 anomalies
  with no business rule, for manual review.

## State (in `pipeline_v2/state/`)
- `last_scored.json`: last scored window. Predict scores every finished window after it, so a
  missed cron run is caught up next time. Training resets it to the end of the training period.
- `sender_stats.parquet`, `seen_countries.parquet`: training stats and first-seen countries.
