#!/usr/bin/env bash
# One foreground command: prepare, check, one smoke update, then full Stage 1.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
bash bootstrap.sh "$@"
bash train.sh --smoke
exec bash train.sh
