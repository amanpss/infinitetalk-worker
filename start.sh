#!/bin/bash
# Serverless worker: RunPod sets RUNPOD_WEBHOOK_GET_JOB. Otherwise we're on a Pod:
# download the models to the volume, run a self-test, and serve the results on port 8000.
set -o pipefail

if [ -n "$RUNPOD_WEBHOOK_GET_JOB" ]; then
    exec python -u /app/handler.py
fi

export MODEL_DIR="${MODEL_DIR:-/workspace/models}"
OUT=/workspace/selftest
mkdir -p "$OUT"
(cd "$OUT" && python -m http.server 8000 >/dev/null 2>&1 &)

echo "Pod mode: preparing models in $MODEL_DIR (logs in $OUT/prepare.log)"
UPLOAD=${HF_UPLOAD_REPO:+--upload $HF_UPLOAD_REPO}
if python -u /app/prepare_models.py --dir "$MODEL_DIR" $PREPARE_ARGS $UPLOAD 2>&1 | tee "$OUT/prepare.log"; then
    python -u /app/handler.py --selftest 2>&1 | tee "$OUT/selftest.log" \
        && echo "SELFTEST PASSED" | tee "$OUT/status.txt" \
        || echo "SELFTEST FAILED" | tee "$OUT/status.txt"
else
    echo "PREPARE FAILED" | tee "$OUT/status.txt"
fi
sleep infinity
