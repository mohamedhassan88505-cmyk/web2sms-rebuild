"""Small helpers shared by every step: DuckDB connection, logging, HTR lookup."""
import logging
import os
import sys

import duckdb
import pandas as pd

import config


def connect():
    """In-memory DuckDB connection with the memory/thread limits from config."""
    os.makedirs(config.TMP_DIR, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=%d" % config.DUCKDB_THREADS)
    con.execute("PRAGMA memory_limit='%s'" % config.DUCKDB_MEMORY_LIMIT)
    con.execute("PRAGMA temp_directory='%s'" % config.TMP_DIR)
    return con


def setup_logging(flow_name):
    os.makedirs(config.LOG_DIR, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(config.LOG_DIR, flow_name + ".log")),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_htr_countries():
    """Return the HTR lookup as a one-column DataFrame named 'country'."""
    path = config.HTR_LOOKUP_PATH
    if path.lower().endswith(".csv"):
        df = pd.read_csv(path, dtype=str)
    else:
        df = pd.read_excel(path, dtype=str, engine="openpyxl")
    names = df[config.HTR_LOOKUP_COLUMN].dropna().str.strip().drop_duplicates()
    return pd.DataFrame({"country": names.values})
