"""
Flow A (every 3 months): aggregate -> features -> train -> save -> score -> export.

Usage:
  python3 train.py                       # last TRAIN_DAYS days, ending yesterday
  python3 train.py --start 2026-09-28 --end 2026-12-18
"""
import argparse
import logging
from datetime import date, datetime, timedelta

import aggregate
import config
import features
import model
import validate
import vertica
from state import write_last_scored
from utils import connect, load_htr_countries, setup_logging

log = logging.getLogger("train")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", help="YYYY-MM-DD (default: end - TRAIN_DAYS + 1)")
    parser.add_argument("--end", help="YYYY-MM-DD (default: yesterday)")
    args = parser.parse_args()

    end = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else date.today() - timedelta(days=1)
    start = (datetime.strptime(args.start, "%Y-%m-%d").date() if args.start
             else end - timedelta(days=config.TRAIN_DAYS - 1))
    start_idx = aggregate.day_to_idx(start)
    end_idx = aggregate.day_to_idx(end) + aggregate.WINDOWS_PER_DAY - 1
    tag = "train_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    log.info("===== TRAIN %s .. %s =====", start, end)

    # 3. read + aggregate each day file
    aggregate.aggregate_range(start, end, config.TRAIN_DATA_DIR)
    files = aggregate.available_agg_files(start, end)
    if not files:
        raise RuntimeError("No aggregated days between %s and %s" % (start, end))

    # 4. stats + features
    con = connect()
    features.build_grain(con, files, load_htr_countries())
    features.compute_sender_stats(con, start_idx, end_idx)
    features.update_seen_countries(con, reset=True)
    features.build_features(con, start_idx, end_idx)

    # 5. features -> agg feature table
    feat_csv = model.export_features(con, tag)
    if config.LOAD_TO_VERTICA:
        vertica.load_csv(feat_csv, config.FEATURES_TABLE)

    # 6-7. train + save
    bundle = model.train(con)
    model.save(bundle, start, end)

    # 8. score the training period + export + business validation
    model.score(con, bundle)
    res_csv = model.export_results(con, tag)
    validate.run(con, tag)

    # 9. results -> results table
    if config.LOAD_TO_VERTICA:
        vertica.load_csv(res_csv, config.RESULTS_TABLE)

    features.save_seen_countries(con)
    write_last_scored(end_idx)
    log.info("===== TRAIN done, model %s =====", bundle["version"])


if __name__ == "__main__":
    setup_logging("train")
    main()
