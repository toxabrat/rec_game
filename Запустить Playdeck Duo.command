#!/bin/zsh
cd -- "${0:A:h}" || exit 1
set -e
if [[ ! -x .venv/bin/python ]]; then
    /usr/bin/env python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import numpy, waitress, werkzeug, prometheus_client, psutil' 2>/dev/null; then
    .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python server.py --open --beta 0
