#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
mkdir -p runs
exec 9>runs/training.lock
flock -n 9 || { echo 'Training or smoke test is already running'; exit 1; }
exec "$RLT_PYTHON" -u -m piper_rlt.stage1 --config config.json --steps 30000 --batch-size 4 --accumulate 16 --save-every 1000 "$@"
