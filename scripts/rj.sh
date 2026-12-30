#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
home="${RJ_HOME:-$PWD}"
args=()
if [[ -n "${RJ_SOCKET:-}" ]]; then args=(--socket "$RJ_SOCKET"); fi
if [[ -x "$home/.venv/bin/restorejev" ]]; then
  exec "$home/.venv/bin/restorejev" ${args[@]+"${args[@]}"} "$@"
fi
echo "Run bash scripts/deploy.sh first." >&2
exit 1
