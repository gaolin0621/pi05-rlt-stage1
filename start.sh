#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p runs
log="runs/train_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup setsid bash train.sh "$@" >"$log" 2>&1 </dev/null &
printf '%s\n' "$!" >runs/train.pid
printf '%s\n' "$log" >runs/latest_log.txt
echo "Launched PID $!; inspect log to confirm successful startup: $log"
