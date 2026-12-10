#!/usr/bin/env bash
# Start the MLIDS monitor. Everything else (capture source, model) is chosen on its setup screen.
# Live capture needs raw sockets, so it runs through sudo and asks for your password.
set -e
cd "$(dirname "$0")/.."
PY="${RAPIDS_PYTHON:-$HOME/miniforge3/envs/rapids/bin/python}"
if [ "$(id -u)" -ne 0 ]; then
    exec sudo "$PY" interface/app.py "$@"
fi
exec "$PY" interface/app.py "$@"
