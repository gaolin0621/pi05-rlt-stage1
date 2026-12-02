#!/usr/bin/env bash
# Optional clean-host setup. Prefer the already verified /opt/pi05-relative environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r requirements.lock.txt
if [[ "${1:-}" != "--install-only" ]]; then
  RLT_PYTHON="$PWD/.venv/bin/python" bash check.sh
fi
