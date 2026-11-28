#!/bin/sh
# Start Antenna Analyzer: http://127.0.0.1:8812/
cd "$(dirname "$0")" || exit 1
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
exec "$PY" server.py "$@"
