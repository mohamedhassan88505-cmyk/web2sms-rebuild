"""
Steps 6-8: train the Isolation Forest, save / load it, score feature rows
and export the results.

Isolation Forest splits on raw values, so no scaling is needed.
NULL features (e.g. growth_rate when the previous 3h had no traffic) are
filled with 0; the is_new flag tells the model about that case.
"""
import json
import logging
import os
import shutil
from datetime import datetime

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

import config
from aggregate import WINDOWS_PER_DAY
from features import FEATURES

log = logging.getLogger(__name__)

LATEST_MODEL = os.path.join(config.MODEL_DIR, "model_latest.pkl")


def _matrix(df, feature_names):
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError("Model features missing from the feature table: %s" % missing)
    X = df[feature_names].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.values


def train(con):
    """Fit on a random sample of the features table. Returns the model bundle."""
    n = con.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    if n > config.TRAIN_SAMPLE_ROWS:
        df = con.execute("SELECT * FROM features USING SAMPLE %d ROWS"
                         % config.TRAIN_SAMPLE_ROWS).fetchdf()
    else:
        df = con.execute("SELECT * FROM features").fetchdf()
    log.info("Training Isolation Forest on %d of %d rows, %d features",
             len(df), n, len(config.MODEL_FEATURES))

    model = IsolationForest(
        n_estimators=config.N_ESTIMATORS,
        contamination=config.CONTAMINATION,
        random_state=config.RANDOM_STATE,
        n_jobs=config.N_JOBS,
    )
    model.fit(_matrix(df, config.MODEL_FEATURES))
    return {
        "model": model,
        "features": list(config.MODEL_FEATURES),
        "version": "IF_3H_" + datetime.now().strftime("%Y%m%d_%H%M"),
        "trained_rows": int(len(df)),
        "contamination": config.CONTAMINATION,
    }


def save(bundle, train_start, train_end):
    """Save as a dated file and copy to model_latest.pkl (used by predict)."""
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    path = os.path.join(config.MODEL_DIR, bundle["version"] + ".pkl")
    joblib.dump(bundle, path)
    shutil.copyfile(path, LATEST_MODEL + ".tmp")
    os.replace(LATEST_MODEL + ".tmp", LATEST_MODEL)
    meta = {k: v for k, v in bundle.items() if k != "model"}
    meta.update({"train_start": str(train_start), "train_end": str(train_end), "file": path})
    with open(os.path.join(config.MODEL_DIR, bundle["version"] + ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Saved model %s", path)


def load():
    bundle = joblib.load(LATEST_MODEL)
    log.info("Loaded model %s", bundle["version"])
    return bundle


def score(con, bundle):
    """
    Score the features table day by day (bounded memory) into table scored.
    anomaly_score: higher = more anomalous.
    rule_hit: the business rule (growth > 150 % or HTR traffic).
    priority: HIGH = model + rule, MEDIUM = model only, LOW = rule only.
    """
    days = [r[0] for r in con.execute(
        "SELECT DISTINCT CAST(floor(window_idx / %d.0) AS INTEGER) FROM features ORDER BY 1"
        % WINDOWS_PER_DAY).fetchall()]
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    con.execute("DROP TABLE IF EXISTS scored")

    for i, d in enumerate(days):
        df = con.execute("SELECT * FROM features WHERE window_idx BETWEEN %d AND %d"
                         % (d * WINDOWS_PER_DAY, (d + 1) * WINDOWS_PER_DAY - 1)).fetchdf()
        X = _matrix(df, bundle["features"])
        df["anomaly_score"] = -bundle["model"].score_samples(X)
        df["is_anomaly"] = (bundle["model"].predict(X) == -1).astype(int)
        rule = (df["growth_rate"].fillna(0) > config.HIGH_GROWTH_THRESHOLD) | (df["htr_flag"] == 1)
        df["rule_hit"] = rule.astype(int)
        df["priority"] = np.select(
            [(df["is_anomaly"] == 1) & rule, df["is_anomaly"] == 1, rule],
            ["HIGH", "MEDIUM", "LOW"], default="NORMAL")
        df["model_version"] = bundle["version"]
        df["run_ts"] = run_ts

        con.register("chunk", df)
        if i == 0:
            con.execute("CREATE TABLE scored AS SELECT * FROM chunk")
        else:
            con.execute("INSERT INTO scored SELECT * FROM chunk")
        con.unregister("chunk")

    n = con.execute("SELECT COUNT(*), SUM(is_anomaly) FROM scored").fetchone()
    log.info("Scored %s rows, %s anomalies", n[0], n[1])


FEATURE_COLS = "window_start, fromnumber, sendername, " + ", ".join(FEATURES.keys())


def export_features(con, tag):
    """Step 4 output: features CSV (with header) for the agg feature table."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    path = os.path.join(config.OUTPUT_DIR, "features_%s.csv" % tag)
    con.execute("COPY (SELECT %s FROM features ORDER BY window_idx) TO '%s' (HEADER, DELIMITER ',')"
                % (FEATURE_COLS, path))
    log.info("Exported %s", path)
    return path


def export_results(con, tag):
    """Step 8: results CSV (features + score + label) for the results table."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    path = os.path.join(config.OUTPUT_DIR, "results_%s.csv" % tag)
    con.execute("COPY (SELECT %s, anomaly_score, is_anomaly, rule_hit, priority, model_version, run_ts "
                "FROM scored ORDER BY window_idx, anomaly_score DESC) TO '%s' (HEADER, DELIMITER ',')"
                % (FEATURE_COLS, path))
    log.info("Exported %s", path)
    return path
