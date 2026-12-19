"""
Step 4: statistics and feature engineering, all in DuckDB SQL.

HOW TO ADD OR REMOVE A FEATURE
------------------------------
1. Add (or delete) one line in FEATURES below: the column name and a SQL
   expression. The expression can use any column of the "base" table
   listed in BASE_COLUMNS.
2. If the model should use it, add its name to config.MODEL_FEATURES.
   Features not in MODEL_FEATURES are still exported for reporting.
3. Retrain (run_train.sh) whenever MODEL_FEATURES changes.

Windows are identified by an integer window_idx = days since 2020-01-01 * 8
+ hour // 3, so "previous 3 hours" is window_idx - 1 and "same 3 hours
yesterday" is window_idx - 8. This keeps every join simple.
"""
import logging
import os
from collections import OrderedDict

import config
from aggregate import EPOCH, WINDOWS_PER_DAY

log = logging.getLogger(__name__)

SENDER_STATS_PATH = os.path.join(config.STATE_DIR, "sender_stats.parquet")
SEEN_COUNTRIES_PATH = os.path.join(config.STATE_DIR, "seen_countries.parquet")

# Columns available to the FEATURES expressions:
BASE_COLUMNS = """
  window_idx, fromnumber, sendername,
  sms_count          SMS in this 3h window
  unique_countries   distinct countries in this 3h window
  htr_flag           1 if any country is in the HTR lookup
  htr_countries      HTR countries in this window joined with '|'
  top_country        country with the most SMS in this window
  prev_sms           SMS in the previous 3h window (NULL = no traffic)
  r7_mean, r7_std    mean / std of the same 3h window over the previous 7 days
  sender_avg, sender_std   mean / std of sms_count over the training period
  new_country_count  countries the sender never sent to before this window
  hour_of_day        start hour of the window (0, 3, ... 21)
  day_of_week        0 = Sunday ... 5 = Friday, 6 = Saturday
"""

GROWTH = "(sms_count - prev_sms) / CAST(prev_sms AS DOUBLE)"

FEATURES = OrderedDict([
    ("sms_count",                 "sms_count"),
    ("unique_countries",          "unique_countries"),
    ("sender_avg",                "sender_avg"),
    ("sender_std",                "sender_std"),
    ("zscore",                    "CASE WHEN sender_std > 0 THEN (sms_count - sender_avg) / sender_std ELSE 0 END"),
    ("prev_sms_count",            "prev_sms"),
    ("growth_rate",               "CASE WHEN prev_sms > 0 THEN %s END" % GROWTH),
    ("is_new",                    "CASE WHEN prev_sms IS NULL THEN 1 ELSE 0 END"),
    ("rolling7_mean",             "r7_mean"),
    ("rolling7_std",              "r7_std"),
    ("rolling7_growth_rate",      "CASE WHEN r7_mean > 0 THEN (sms_count - r7_mean) / r7_mean END"),
    ("new_foreign_country_count", "new_country_count"),
    ("htr_flag",                  "htr_flag"),
    ("hour_of_day",               "hour_of_day"),
    ("is_night",                  "CASE WHEN hour_of_day >= %d AND hour_of_day < %d THEN 1 ELSE 0 END" % config.NIGHT_HOURS),
    ("day_of_week",               "day_of_week"),
    ("is_weekend",                "CASE WHEN day_of_week IN (%d, %d) THEN 1 ELSE 0 END" % config.WEEKEND_DAYS),
    # reporting only (text), never in MODEL_FEATURES
    ("htr_countries",             "htr_countries"),
    ("growth_driver_country",     "CASE WHEN prev_sms > 0 AND %s > %s THEN top_country END"
                                  % (GROWTH, config.HIGH_GROWTH_THRESHOLD)),
])

KEYS = "fromnumber, sendername"


def _create(con, name, select_sql):
    """CREATE OR REPLACE TABLE (DuckDB 0.3 has no OR REPLACE for tables)."""
    con.execute("DROP TABLE IF EXISTS %s" % name)
    con.execute("CREATE TABLE %s AS %s" % (name, select_sql))


def _parquet_list(files):
    return "[" + ", ".join("'%s'" % f for f in files) + "]"


def _window_start_sql(idx):
    return ("CAST(DATE '{e}' + CAST(floor({i} / {w}.0) AS INTEGER) AS TIMESTAMP)"
            " + ({i} % {w}) * {h} * INTERVAL '1 hour'").format(
        e=EPOCH, i=idx, w=WINDOWS_PER_DAY, h=config.WINDOW_HOURS)


def build_grain(con, agg_files, htr_df):
    """Create table g: one row per window + FromNumber + SenderName."""
    con.execute("CREATE OR REPLACE VIEW cw AS SELECT window_idx, fromnumber, sendername, "
                "countrycode, CAST(SUM(sms) AS BIGINT) AS sms FROM parquet_scan(%s) GROUP BY 1, 2, 3, 4"
                % _parquet_list(agg_files))
    con.register("htr_lookup", htr_df)
    _create(con, "g", """
        SELECT cw.window_idx, cw.fromnumber, cw.sendername,
               CAST(SUM(cw.sms) AS BIGINT)                    AS sms_count,
               COUNT(DISTINCT cw.countrycode)                 AS unique_countries,
               MAX(CASE WHEN h.country IS NULL THEN 0 ELSE 1 END) AS htr_flag,
               string_agg(DISTINCT h.country, '|')            AS htr_countries,
               arg_max(cw.countrycode, cw.sms)                AS top_country
        FROM cw LEFT JOIN htr_lookup h ON cw.countrycode = h.country
        GROUP BY 1, 2, 3
    """)
    log.info("Grain rows: %s", con.execute("SELECT COUNT(*) FROM g").fetchone()[0])


def compute_sender_stats(con, start_idx, end_idx):
    """Training only: mean/std of sms_count per FromNumber+SenderName."""
    _create(con, "sender_stats", """
        SELECT {k}, AVG(sms_count) AS sender_avg, STDDEV_SAMP(sms_count) AS sender_std
        FROM g WHERE window_idx BETWEEN {s} AND {e} GROUP BY {k}
    """.format(k=KEYS, s=start_idx, e=end_idx))
    os.makedirs(config.STATE_DIR, exist_ok=True)
    con.execute("COPY sender_stats TO '%s' (FORMAT PARQUET)" % SENDER_STATS_PATH)


def load_sender_stats(con):
    _create(con, "sender_stats", "SELECT * FROM parquet_scan('%s')" % SENDER_STATS_PATH)


def update_seen_countries(con, reset):
    """
    first_idx = first window each sender sent to each country.
    Training (reset=True) rebuilds it from the training data; predict merges
    the new windows into the saved state, so "never before" covers all history.
    """
    union_old = ""
    if not reset and os.path.exists(SEEN_COUNTRIES_PATH):
        union_old = ("UNION ALL SELECT sendername, countrycode, first_idx "
                     "FROM parquet_scan('%s')" % SEEN_COUNTRIES_PATH)
    _create(con, "seen", """
        SELECT sendername, countrycode, MIN(first_idx) AS first_idx FROM (
            SELECT sendername, countrycode, MIN(window_idx) AS first_idx FROM cw GROUP BY 1, 2
            {old}
        ) t GROUP BY 1, 2
    """.format(old=union_old))


def save_seen_countries(con):
    os.makedirs(config.STATE_DIR, exist_ok=True)
    tmp = SEEN_COUNTRIES_PATH + ".tmp"
    con.execute("COPY seen TO '%s' (FORMAT PARQUET)" % tmp)
    os.replace(tmp, SEEN_COUNTRIES_PATH)


def build_features(con, start_idx, end_idx):
    """Create table features for windows start_idx..end_idx (needs g, seen, sender_stats)."""
    _create(con, "new_countries", """
        SELECT cw.window_idx, cw.fromnumber, cw.sendername,
               COUNT(DISTINCT cw.countrycode) AS new_country_count
        FROM cw
        JOIN seen s ON s.sendername = cw.sendername AND s.countrycode = cw.countrycode
        JOIN (SELECT sendername, MIN(first_idx) AS sender_first FROM seen GROUP BY 1) f
             ON f.sendername = cw.sendername
        WHERE cw.window_idx BETWEEN {s} AND {e}
          AND s.first_idx = cw.window_idx        -- first time this country shows up
          AND cw.window_idx > f.sender_first     -- not the sender's very first window
        GROUP BY 1, 2, 3
    """.format(s=start_idx, e=end_idx))

    _create(con, "rolling", """
        SELECT g.window_idx, g.fromnumber, g.sendername,
               AVG(h.sms_count) AS r7_mean, STDDEV_SAMP(h.sms_count) AS r7_std
        FROM g JOIN g h
          ON h.fromnumber = g.fromnumber AND h.sendername = g.sendername
         AND h.window_idx % {w} = g.window_idx % {w}
         AND h.window_idx <  g.window_idx
         AND h.window_idx >= g.window_idx - {w} * {d}
        WHERE g.window_idx BETWEEN {s} AND {e}
        GROUP BY 1, 2, 3
    """.format(w=WINDOWS_PER_DAY, d=config.ROLLING_DAYS, s=start_idx, e=end_idx))

    base = """
        SELECT g.*,
               p.sms_count AS prev_sms,
               r.r7_mean, r.r7_std,
               st.sender_avg, st.sender_std,
               COALESCE(n.new_country_count, 0) AS new_country_count,
               (g.window_idx % {w}) * {h} AS hour_of_day,
               dayofweek(DATE '{ep}' + CAST(floor(g.window_idx / {w}.0) AS INTEGER)) AS day_of_week
        FROM g
        LEFT JOIN g p  ON p.fromnumber = g.fromnumber AND p.sendername = g.sendername
                      AND p.window_idx = g.window_idx - 1
        LEFT JOIN rolling r       ON r.window_idx = g.window_idx AND r.fromnumber = g.fromnumber
                                 AND r.sendername = g.sendername
        LEFT JOIN new_countries n ON n.window_idx = g.window_idx AND n.fromnumber = g.fromnumber
                                 AND n.sendername = g.sendername
        LEFT JOIN sender_stats st ON st.fromnumber = g.fromnumber AND st.sendername = g.sendername
        WHERE g.window_idx BETWEEN {s} AND {e}
    """.format(w=WINDOWS_PER_DAY, h=config.WINDOW_HOURS, ep=EPOCH, s=start_idx, e=end_idx)

    select = ",\n".join("    %s AS %s" % (expr, name) for name, expr in FEATURES.items())
    _create(con, "features", """
        SELECT window_idx, {ws} AS window_start, fromnumber, sendername,
        {sel}
        FROM ({base}) b
    """.format(ws=_window_start_sql("window_idx"), sel=select, base=base))
    n = con.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    log.info("Feature rows for windows %s..%s: %s", start_idx, end_idx, n)
    return n
