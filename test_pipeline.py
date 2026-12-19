"""
End-to-end test on synthetic data (no Vertica). Run from the project folder:
    python3 tests/test_pipeline.py
Builds 12 days of fake gzip CSV files in a temp folder, trains on 10 days,
predicts day 11 in two runs, and checks the features against hand-computed values.
"""
import gzip
import os
import random
import sys
import tempfile
from datetime import date, datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

ROOT = tempfile.mkdtemp(prefix="web2sms_test_")
config.TRAIN_DATA_DIR = config.PREDICT_DATA_DIR = os.path.join(ROOT, "raw")
config.WORK_DIR = os.path.join(ROOT, "work")
for name in ("AGG_DIR", "STATE_DIR", "MODEL_DIR", "OUTPUT_DIR", "LOG_DIR", "TMP_DIR"):
    setattr(config, name, os.path.join(config.WORK_DIR, name.lower()))
config.HTR_LOOKUP_PATH = os.path.join(ROOT, "HTR.xlsx")
config.LOAD_TO_VERTICA = False
config.DUCKDB_THREADS = 2
config.DUCKDB_MEMORY_LIMIT = "2GB"
config.N_ESTIMATORS = 50

import pandas as pd  # noqa: E402
import features  # noqa: E402
import predict  # noqa: E402
import train  # noqa: E402
from utils import setup_logging  # noqa: E402

START = date(2026, 12, 1)
DAYS = 12
COUNTRIES = ["Egypt", "Saudi Arabia", "UAE", "Kuwait"]
HTR = ["Somalia", "Chad"]


def write_day(day, rows):
    os.makedirs(config.TRAIN_DATA_DIR, exist_ok=True)
    path = os.path.join(config.TRAIN_DATA_DIR, day.strftime(config.FILE_NAME_FORMAT))
    with gzip.open(path, "wt") as f:          # .csv name, gzip content (like the real files)
        for ts, frm, sender, country, n in rows:
            f.write("%s,%s,e1,%s,2010000000,%s,%s,%d,x,DELIVERED\n"
                    % (ts.date(), ts.strftime("%Y-%m-%d %H:%M:%S"), frm, sender, country, n))


def make_data():
    random.seed(1)
    pd.DataFrame({"COUNTRY": HTR}).to_excel(config.HTR_LOOKUP_PATH, index=False)
    for d in range(DAYS):
        day = START + timedelta(days=d)
        rows = []
        for h in range(24):
            ts = datetime(day.year, day.month, day.day, h, 10)
            for s in range(30):
                rows.append((ts, "10%03d" % s, "SENDER%02d" % s, random.choice(COUNTRIES[:2]),
                             random.randint(5, 15)))
            # TEST sender: 10 SMS each window-hour to Egypt, a fixed pattern
            rows.append((ts, "99999", "TESTER", "Egypt", 10))
        if d == 10:
            # day 11, 06:00-09:00: TESTER bursts to Chad (HTR, new country) -> growth + HTR
            for h in (6, 7, 8):
                rows.append((datetime(day.year, day.month, day.day, h, 20), "99999", "TESTER", "Chad", 500))
            # a brand-new sender at 12:00-15:00
            rows.append((datetime(day.year, day.month, day.day, 13, 0), "55555", "NEWBIE", "UAE", 40))
        write_day(day, rows)


def run():
    setup_logging("test")
    make_data()
    sys.argv = ["train.py", "--start", "2026-12-01", "--end", "2026-12-10"]
    train.main()
    sys.argv = ["predict.py", "--now", "2026-12-11 12:05"]   # scores 00:00..09:00
    predict.main()
    sys.argv = ["predict.py", "--now", "2026-12-11 16:30"]   # scores 09:00..15:00
    predict.main()
    sys.argv = ["predict.py", "--now", "2026-12-11 16:40"]   # nothing new
    predict.main()

    out = config.OUTPUT_DIR
    res = sorted(f for f in os.listdir(out) if f.startswith("results_predict"))
    r1 = pd.read_csv(os.path.join(out, res[0]))
    r2 = pd.read_csv(os.path.join(out, res[1]))
    t = r1[(r1.sendername == "TESTER") & (r1.window_start == "2026-12-11 06:00:00")].iloc[0]
    print(t.to_string())

    # TESTER baseline: 3 rows x 10 = 30 SMS per window; burst adds 1500 to Chad
    assert t.sms_count == 1530
    assert t.prev_sms_count == 30
    assert abs(t.growth_rate - 50.0) < 1e-9          # (1530 - 30) / 30
    assert t.is_new == 0
    assert t.rolling7_mean == 30 and t.rolling7_std == 0
    assert abs(t.rolling7_growth_rate - 50.0) < 1e-9
    assert t.unique_countries == 2
    assert t.new_foreign_country_count == 1           # Chad never seen before
    assert t.htr_flag == 1 and t.htr_countries == "Chad"
    assert t.growth_driver_country == "Chad"
    assert t.hour_of_day == 6 and t.is_night == 0
    assert t.day_of_week == 5 and t.is_weekend == 1   # 2026-12-11 is a Friday
    assert t.sender_avg == 30 and t.zscore == 0       # std 0 in training -> zscore 0
    assert t.is_anomaly == 1 and t.priority == "HIGH"

    n0 = r1[(r1.sendername == "TESTER") & (r1.window_start == "2026-12-11 00:00:00")].iloc[0]
    assert n0.is_night == 1 and pd.isna(n0.growth_driver_country) and n0.htr_flag == 0

    back = r1[(r1.sendername == "TESTER") & (r1.window_start == "2026-12-11 09:00:00")].iloc[0]
    assert back.prev_sms_count == 1530 and back.new_foreign_country_count == 0  # Chad no longer new

    nb = r2[r2.sendername == "NEWBIE"].iloc[0]
    assert nb.is_new == 1 and pd.isna(nb.growth_rate) and pd.isna(nb.sender_avg)
    assert nb.new_foreign_country_count == 0          # first window of a sender counts 0

    windows = sorted(set(r1.window_start) | set(r2.window_start))
    assert windows == ["2026-12-11 %02d:00:00" % h for h in (0, 3, 6, 9, 12)], windows
    print("\nVALIDATION (train):")
    print(open(os.path.join(out, [f for f in os.listdir(out) if f.startswith("validation_train")][0])).read())
    print("ALL CHECKS PASSED, files in", ROOT)


if __name__ == "__main__":
    run()
