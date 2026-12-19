"""
All settings for the Web2SMS anomaly pipeline live here.
Edit this file, not the code, when a path or a threshold changes.
"""
import os

BASE_DIR = "/data_tableau/Anomaly_Detection/web2sms"

# ---------------------------------------------------------------- input files
# Daily raw files (CSV, plain or gzip/zip compressed), one file per day.
TRAIN_DATA_DIR = os.path.join(BASE_DIR, "files_extraction")
PREDICT_DATA_DIR = os.path.join(BASE_DIR, "files_extraction")
FILE_NAME_FORMAT = "web2sms_%Y_%m_%d.csv"     # strftime pattern
CSV_DELIMITER = ","
CSV_HAS_HEADER = False

# Column order of the raw file (all read as text, then cast where needed).
RAW_COLUMNS = [
    "event_day", "event_ts", "entity_id", "fromnumber", "tonumber",
    "sendername", "countrycode", "sms_count", "archive_ts", "final_status",
]

# HTR (hard-to-reach) countries lookup: Excel file, one column of names
# spelled exactly like the countrycode column in the raw data.
HTR_LOOKUP_PATH = os.path.join(BASE_DIR, "HTR.xlsx")
HTR_LOOKUP_COLUMN = "COUNTRY"

# --------------------------------------------------------- working folders
WORK_DIR = os.path.join(BASE_DIR, "pipeline_v2")
AGG_DIR = os.path.join(WORK_DIR, "agg_daily")      # one parquet per day
STATE_DIR = os.path.join(WORK_DIR, "state")        # sender stats, seen countries
MODEL_DIR = os.path.join(WORK_DIR, "models")
OUTPUT_DIR = os.path.join(WORK_DIR, "output")      # exported CSVs
LOG_DIR = os.path.join(WORK_DIR, "logs")
TMP_DIR = os.path.join(WORK_DIR, "tmp")            # unzip + DuckDB spill

# Keep this many days of daily aggregates on disk (needs >= 8 for rolling 7).
AGG_KEEP_DAYS = 100

# --------------------------------------------------------------- business
WINDOW_HOURS = 3                 # fixed windows 00-03, 03-06, ... 21-24
HIGH_GROWTH_THRESHOLD = 1.5      # 150 %: fills growth_driver_country
NIGHT_HOURS = (0, 6)             # 12 AM up to 6 AM
WEEKEND_DAYS = (5, 6)            # DuckDB dayofweek: 0=Sun ... 5=Fri, 6=Sat
ROLLING_DAYS = 7                 # same 3h window, previous 7 days (shift 1 day)

# Training window for the quarterly flow (days before today).
TRAIN_DAYS = 90

# Predict flow: only score windows that ended at least this many minutes ago
# (gives the extraction time to land the last records of the window).
PREDICT_LATENCY_MINUTES = 0

# ------------------------------------------------------------------ model
# Model features: add / remove names here. Each name must exist in
# features.FEATURES. Everything else in FEATURES is reporting only.
MODEL_FEATURES = [
    "sms_count",
    "unique_countries",
    "sender_avg",
    "sender_std",
    "zscore",
    "growth_rate",
    "rolling7_growth_rate",
    "rolling7_std",
    "new_foreign_country_count",
    "htr_flag",
    "is_new",
    "is_night",
    "is_weekend",
]

CONTAMINATION = 0.01
N_ESTIMATORS = 300
RANDOM_STATE = 42
N_JOBS = -1
# Rows sampled to fit the model (Isolation Forest only uses 256 rows per
# tree, so a few million rows is plenty and keeps memory low).
TRAIN_SAMPLE_ROWS = 5000000

# ---------------------------------------------------------------- DuckDB
DUCKDB_THREADS = 8
DUCKDB_MEMORY_LIMIT = "24GB"

# --------------------------------------------------------------- Vertica
LOAD_TO_VERTICA = True
FEATURES_TABLE = "EVENTS.AGG_FEATURES_WEB_SPEC_FEAT_V2"
RESULTS_TABLE = "EVENTS.ANOMALY_RESULTS_WEB_SPEC_FEAT_V2"
