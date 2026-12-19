#!/bin/bash
# Flow A: retrain every 3 months. Extract + cleansing run before this (your scripts).
set -euo pipefail
PROJECT_DIR="/data_tableau/Anomaly_Detection/web2sms/pipeline_v2/code"
VERTICA_ENV="/data_tableau/Anomaly_Detection/web2sms/3_features_only/setVerticaEnv.sh"
LOCK_FILE="/tmp/web2sms_anomaly.lock"      # shared with run_predict.sh: never run both at once

cd "$PROJECT_DIR"
source "$VERTICA_ENV"
exec 9>"$LOCK_FILE"
flock 9    # training waits for a running predict to finish

echo "==== TRAIN start $(date) ===="
python3 train.py "$@"
echo "==== TRAIN end $(date) ===="
