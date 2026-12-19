"""Remembers the last 3h window that was scored, so each predict run picks up where the last stopped."""
import json
import os

import config
from aggregate import idx_to_datetime

LAST_SCORED_PATH = os.path.join(config.STATE_DIR, "last_scored.json")


def read_last_scored():
    if not os.path.exists(LAST_SCORED_PATH):
        return None
    with open(LAST_SCORED_PATH) as f:
        return json.load(f)["last_scored_idx"]


def write_last_scored(idx):
    os.makedirs(config.STATE_DIR, exist_ok=True)
    with open(LAST_SCORED_PATH + ".tmp", "w") as f:
        json.dump({"last_scored_idx": idx, "window_start": str(idx_to_datetime(idx))}, f)
    os.replace(LAST_SCORED_PATH + ".tmp", LAST_SCORED_PATH)
