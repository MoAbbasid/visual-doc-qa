#!/usr/bin/env bash
# Start the model service and the API service in the background. Logs go to logs/, pids to run/.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then set -a; . ./.env; set +a; fi
mkdir -p logs run
nohup vdqa-model > logs/model.log 2>&1 &
echo $! > run/model.pid
nohup vdqa-api > logs/api.log 2>&1 &
echo $! > run/api.pid
API="http://127.0.0.1:${VDQA_API_PORT:-8000}"
for _ in $(seq 1 60); do
  if curl -fs "$API/healthz" > /dev/null; then break; fi
  sleep 1
done
curl -fs "$API/healthz" > /dev/null || { echo "API did not start, see logs/api.log"; exit 1; }
echo "API is up at $API. The model service loads in the background: curl $API/readyz"
