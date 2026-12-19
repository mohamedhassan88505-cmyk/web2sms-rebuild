"""
Flow B (every 4 hours): score every finished 3h window not scored yet,
using the latest model from the quarterly training.

Usage:
  python3 predict.py                         # up to the last finished window
  python3 predict.py --now "2026-12-19 12:00"  # pretend the time (for re-runs/tests)
"""
import argparse
import logging
from datetime import datetime, timedelta

import aggregate
import config
import features
import model
import validate
import vertica
from state import read_last_scored, write_last_scored
from utils import connect, load_htr_countries, setup_logging

log = logging.getLogger("predict")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--now", help="YYYY-MM-DD HH:MM (default: current time)")
    args = parser.parse_args()
    now = datetime.strptime(args.now, "%Y-%m-%d %H:%M") if args.now else datetime.now()

    last_scored = read_last_scored()
    if last_scored is None:
        raise RuntimeError("No last_scored state: run train.py first")
    last_finished = aggregate.datetime_to_idx(
        now - timedelta(minutes=config.PREDICT_LATENCY_MINUTES)) - 1
    if last_finished <= last_scored:
        log.info("Nothing new to score (last scored %s)", aggregate.idx_to_datetime(last_scored))
        return

    start_idx, end_idx = last_scored + 1, last_finished
    first_day = aggregate.idx_to_datetime(start_idx).date()
    last_day = aggregate.idx_to_datetime(end_idx).date()
    history_day = first_day - timedelta(days=config.ROLLING_DAYS)
    tag = "predict_upto_" + aggregate.idx_to_datetime(end_idx).strftime("%Y%m%d_%H%M")
    log.info("===== PREDICT windows %s .. %s =====",
             aggregate.idx_to_datetime(start_idx), aggregate.idx_to_datetime(end_idx))

    # 3. aggregate: re-read the days being scored (their files may have grown),
    #    reuse saved aggregates for the 7-day history
    days_to_score = set(first_day + timedelta(days=i) for i in range((last_day - first_day).days + 1))
    aggregate.aggregate_range(history_day, last_day, config.PREDICT_DATA_DIR, force_days=days_to_score)
    files = aggregate.available_agg_files(history_day, last_day)

    # 4. features (sender stats come from the training period)
    con = connect()
    features.build_grain(con, files, load_htr_countries())
    features.load_sender_stats(con)
    features.update_seen_countries(con, reset=False)
    if features.build_features(con, start_idx, end_idx) == 0:
        log.warning("No traffic in the windows to score")
        write_last_scored(end_idx)
        return

    # 5. features -> agg feature table
    feat_csv = model.export_features(con, tag)
    if config.LOAD_TO_VERTICA:
        vertica.load_csv(feat_csv, config.FEATURES_TABLE)

    # 6-8. load model, score, export, validate
    bundle = model.load()
    model.score(con, bundle)
    res_csv = model.export_results(con, tag)
    validate.run(con, tag)

    # 9. results -> results table
    if config.LOAD_TO_VERTICA:
        vertica.load_csv(res_csv, config.RESULTS_TABLE)

    features.save_seen_countries(con)
    write_last_scored(end_idx)
    aggregate.cleanup_old_aggregates(now.date())
    log.info("===== PREDICT done =====")


if __name__ == "__main__":
    setup_logging("predict")
    main()
