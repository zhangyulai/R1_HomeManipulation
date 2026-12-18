#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source ./scripts/start_env.sh
exec 9>>logs/launch.lock
flock -n 9 || { echo "A trainer is already running." >&2; exit 1; }
bash scripts/setup.sh
exec .venv/bin/python -u -m training.train "$@"
