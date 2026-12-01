#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${DASO_PYTHON:-python3.11}" -m venv .venv
.venv/bin/python -m pip install -r revision/requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s revision/tests -v
.venv/bin/python -m revision.workflow inspect
