#!/bin/bash
# Flow B: score every 4 hours. Extract + cleansing run before this (your scripts).
set -euo pipefail
PROJECT_DIR="/data_tableau/Anomaly_Detection/web2sms/pipeline_v2/code"
VERTICA_ENV="/data_tableau/Anomaly_Detection/web2sms/3_features_only/setVerticaEnv.sh"
LOCK_FILE="/tmp/web2sms_anomaly.lock"

cd "$PROJECT_DIR"
source "$VERTICA_ENV"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "$(date) another run (train or predict) is still going, skipping"
    exit 0
fi

echo "==== PREDICT start $(date) ===="
python3 predict.py "$@"
echo "==== PREDICT end $(date) ===="
