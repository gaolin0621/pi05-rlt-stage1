#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
mkdir -p runs
"$RLT_PYTHON" check_environment.py
"$RLT_PYTHON" validate_data.py
"$RLT_PYTHON" -m unittest discover -s tests
