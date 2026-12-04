#!/usr/bin/env bash
# Install everything and run the project:   bash run_mac_linux.sh
# First run: about 3-5 minutes (downloads libraries). Later runs: about 1 minute.
set -e
cd "$(dirname "$0")"
PY=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then
    PY="$cand"; break
  fi
done
if [ -z "$PY" ]; then
  echo "PROBLEM: Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ and run again."
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "Creating a private Python environment in .venv ..."
  "$PY" -m venv .venv
fi
echo "Installing / checking libraries (first time takes a few minutes) ..."
.venv/bin/python -m pip install --upgrade pip --quiet
.venv/bin/python -m pip install -r requirements.txt --quiet
.venv/bin/python run_all.py --dashboard
