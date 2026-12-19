"""
Step 3: read one raw daily file with DuckDB and aggregate it to
3-hour windows per FromNumber + SenderName + country.

The output is a small parquet file per day in config.AGG_DIR. Keeping the
country level lets the feature step compute unique countries, HTR
countries, the growth driver country and new countries without ever
reading the raw files again.
"""
import logging
import os
import shutil
import zipfile
from datetime import date, datetime, timedelta

import config
from utils import connect

log = logging.getLogger(__name__)

# Day 0 for the integer window index (window_idx = days * 8 + hour // 3).
EPOCH = "2020-01-01"
WINDOWS_PER_DAY = 24 // config.WINDOW_HOURS
EPOCH_DATE = date(2020, 1, 1)


def day_to_idx(day):
    """window_idx of the first window (00:00) of a day."""
    return (day - EPOCH_DATE).days * WINDOWS_PER_DAY


def datetime_to_idx(dt):
    return day_to_idx(dt.date()) + dt.hour // config.WINDOW_HOURS


def idx_to_datetime(idx):
    day = EPOCH_DATE + timedelta(days=idx // WINDOWS_PER_DAY)
    return datetime(day.year, day.month, day.day) + timedelta(
        hours=(idx % WINDOWS_PER_DAY) * config.WINDOW_HOURS)


def raw_file_path(data_dir, day):
    return os.path.join(data_dir, day.strftime(config.FILE_NAME_FORMAT))


def agg_file_path(day):
    return os.path.join(config.AGG_DIR, "agg_%s.parquet" % day.strftime("%Y-%m-%d"))


def _compression(path):
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic[:2] == b"\x1f\x8b":
        return "gzip"
    if magic == b"PK\x03\x04":
        return "zip"
    return "none"


def _unzip_to_tmp(path):
    """DuckDB cannot read .zip archives, so extract the single CSV inside."""
    os.makedirs(config.TMP_DIR, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        member = zf.namelist()[0]
        out_path = os.path.join(config.TMP_DIR, os.path.basename(path) + ".unzipped")
        with zf.open(member) as src, open(out_path, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
    return out_path


def aggregate_day(day, data_dir, force=False):
    """Aggregate one raw daily file into its parquet. Returns False if missing."""
    src = raw_file_path(data_dir, day)
    dst = agg_file_path(day)

    if os.path.exists(dst) and not force:
        log.info("Already aggregated, skipping %s", dst)
        return True
    if not os.path.exists(src):
        log.warning("Raw file missing, skipping: %s", src)
        return False

    comp = _compression(src)
    read_path, tmp_path = src, None
    if comp == "zip":
        tmp_path = read_path = _unzip_to_tmp(src)
        comp = "none"

    columns = ", ".join("'%s': 'VARCHAR'" % c for c in config.RAW_COLUMNS)
    sql = """
        COPY (
            SELECT
                date_diff('day', DATE '{epoch}', CAST(ts AS DATE)) * {wpd}
                    + CAST(floor(extract(hour FROM ts) / {wh}) AS INTEGER) AS window_idx,
                fromnumber,
                sendername,
                countrycode,
                CAST(SUM(sms) AS BIGINT) AS sms
            FROM (
                SELECT CAST(event_ts AS TIMESTAMP) AS ts,
                       fromnumber, sendername, countrycode,
                       CAST(sms_count AS BIGINT) AS sms
                FROM read_csv('{path}', delim='{delim}', header={header},
                              compression='{comp}', columns={{{columns}}})
                WHERE event_ts IS NOT NULL
            ) raw
            GROUP BY 1, 2, 3, 4
        ) TO '{dst}' (FORMAT PARQUET)
    """.format(
        epoch=EPOCH, wpd=WINDOWS_PER_DAY, wh=config.WINDOW_HOURS,
        path=read_path, delim=config.CSV_DELIMITER,
        header="True" if config.CSV_HAS_HEADER else "False",
        comp=comp, columns=columns, dst=dst + ".tmp",
    )

    os.makedirs(config.AGG_DIR, exist_ok=True)
    con = connect()
    try:
        con.execute(sql)
    finally:
        con.close()
        if tmp_path:
            os.remove(tmp_path)
    os.replace(dst + ".tmp", dst)     # only a finished file gets the real name
    log.info("Aggregated %s -> %s", src, dst)
    return True


def aggregate_range(start_day, end_day, data_dir, force_days=()):
    """Aggregate every day from start_day to end_day (inclusive)."""
    day = start_day
    while day <= end_day:
        aggregate_day(day, data_dir, force=day in force_days)
        day += timedelta(days=1)


def available_agg_files(start_day, end_day):
    files = []
    day = start_day
    while day <= end_day:
        path = agg_file_path(day)
        if os.path.exists(path):
            files.append(path)
        day += timedelta(days=1)
    return files


def cleanup_old_aggregates(today):
    """Delete daily aggregates older than config.AGG_KEEP_DAYS."""
    limit = (today - timedelta(days=config.AGG_KEEP_DAYS)).strftime("%Y-%m-%d")
    for name in os.listdir(config.AGG_DIR):
        if name.startswith("agg_") and name[4:14] < limit:
            os.remove(os.path.join(config.AGG_DIR, name))
            log.info("Removed old aggregate %s", name)
