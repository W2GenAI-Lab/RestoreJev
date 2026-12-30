#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${RJ_HOME:-$PWD}/.venv/bin/python"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    python_bin="${PYTHON:-python3}"
elif [[ ! -x "$python_bin" ]]; then
    echo "Run bash scripts/deploy.sh install first." >&2
    exit 1
fi
exec "$python_bin" -B scripts/inference.py "$@"
