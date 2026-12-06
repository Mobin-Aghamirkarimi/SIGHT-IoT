#!/usr/bin/env bash
# One-command setup on Linux or macOS.  Run it from this folder:   bash setup_env.sh
# It creates a Python environment in .venv, installs the pinned packages, sets the two Ollama server
# settings (one request at a time, one model in memory), pulls the five models and prints the next command.
# It is safe to run again.  Afterwards the programs are started with .venv/bin/python (no activation needed).  Options:  --no-pull  (do not pull models)   --no-service  (do not touch the Ollama service)
set -euo pipefail
cd "$(dirname "$0")"
PULL=1; SERVICE=1
for a in "$@"; do
  case "$a" in
    --no-pull) PULL=0 ;;
    --no-service) SERVICE=0 ;;
    *) echo "unknown option: $a"; exit 2 ;;
  esac
done

echo "== 1. Python 3.12 or 3.13"
PY=""
for c in python3.13 python3.12 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,12) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Python 3.12 or 3.13 was not found. Install it (Ubuntu: sudo apt install python3.12 python3.12-venv) and run this script again."
  exit 1
fi
echo "using $($PY --version)"

echo "== 2. Environment in .venv and the pinned packages"
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
python -c "import numpy, pandas, scipy, sklearn; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__, 'scikit-learn', sklearn.__version__)"

echo "== 3. GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,power.draw --format=csv,noheader || true
else
  echo "nvidia-smi not found: install the NVIDIA driver first."
fi

echo "== 4. Ollama"
if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Install version 0.5.0 or later (see RUNBOOK.md), then run this script again."
  exit 1
fi
ollama --version
# The unit list is read into a variable first: a pipe into `grep -q` can fail under pipefail (broken pipe).
UNITS=""
if [ "$SERVICE" = 1 ] && command -v systemctl >/dev/null 2>&1; then
  UNITS="$(systemctl list-unit-files 2>/dev/null || true)"
fi
if [[ $'\n'"$UNITS" == *$'\n'ollama.service* ]]; then
  echo "Ollama runs as a service: writing the two settings into a drop-in file (asks for the sudo password)."
  sudo mkdir -p /etc/systemd/system/ollama.service.d
  printf '[Service]\nEnvironment="OLLAMA_NUM_PARALLEL=1"\nEnvironment="OLLAMA_MAX_LOADED_MODELS=1"\n' \
    | sudo tee /etc/systemd/system/ollama.service.d/one-request.conf >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl restart ollama
  systemctl show ollama --property=Environment
elif [ "$(uname)" = "Darwin" ]; then
  launchctl setenv OLLAMA_NUM_PARALLEL 1
  launchctl setenv OLLAMA_MAX_LOADED_MODELS 1
  echo "Settings stored with launchctl. Quit Ollama and open it again."
else
  echo "Ollama is not a systemd service here. Start it yourself with:"
  echo "  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve"
fi

if [ "$PULL" = 1 ]; then
  echo "== 5. The five models (12.1 GB)"
  for m in llama3.2 gemma2:2b granite3.1-dense:2b qwen2.5:3b llama3.1:8b; do
    ollama pull "$m"
  done
fi

echo
echo "Setup finished. Next, from this folder:"
echo "  .venv/bin/python run_all.py --until G-0"
