#!/usr/bin/env bash
# Resolve all paths from the repository root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python3}" -B scripts/deploy.py "$@"
