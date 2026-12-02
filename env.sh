#!/usr/bin/env bash
RLT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$RLT_ROOT/.venv/bin/python" ]]; then
  RLT_PYTHON="${RLT_PYTHON:-$RLT_ROOT/.venv/bin/python}"
else
  RLT_PYTHON="${RLT_PYTHON:-/opt/pi05-relative/bin/python}"
fi
[[ -x "$RLT_PYTHON" ]] || { echo "Python not found: $RLT_PYTHON" >&2; return 1; }
if [[ ! -d "$RLT_ROOT/runtime/source/lerobot" ]]; then
  mkdir -p "$RLT_ROOT/runtime/source"
  tar -xzf "$RLT_ROOT/runtime/lerobot051.tar.gz" -C "$RLT_ROOT/runtime/source"
fi
export PYTHONPATH="$RLT_ROOT/runtime/source:$RLT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d /root/gpufree-data/hf_cache && -r /root/gpufree-data/hf_cache ]]; then
  export HF_HOME="${HF_HOME:-/root/gpufree-data/hf_cache}"
else
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONNOUSERSITE=1
