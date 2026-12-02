#!/usr/bin/env bash
# Install/download/check only. Does not launch training or motor control.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == '--existing-env' ]]; then
  shift
else
  bash setup_new_environment.sh --install-only
  export RLT_PYTHON="$PWD/.venv/bin/python"
fi
source ./env.sh
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$RLT_PYTHON" prepare_assets.py "$@"
bash check.sh
printf '%s\n' 'Preparation passed. When GPU is free: bash train.sh --smoke, then bash start.sh'
