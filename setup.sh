#!/usr/bin/env bash
# One-time setup: clone the upstream Kronos model code and install deps.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d Kronos ]; then
  echo "cloning Kronos ..."
  git clone --depth 1 https://github.com/shiyu-coder/Kronos
fi

if [ ! -d .venv ]; then
  echo "creating .venv ..."
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

# Torch is the one dependency that must match your CUDA build. Override with
# TORCH_INDEX=... ; the default is CPU/whatever pip resolves for your platform.
if [ -n "${TORCH_INDEX:-}" ]; then
  pip install torch --index-url "$TORCH_INDEX"
fi
pip install -r requirements.txt

echo
echo "done. next:  source .venv/bin/activate && python predict_today.py"
