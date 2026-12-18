#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
[[ "$(pwd -P)" == "/home/zyl/EmbodiedProjects/R1_HomeManipulation" ]] || exit 2
source ./runtime.env
if [[ ! -x .venv/bin/python ]]; then
    bash scripts/setup.sh
fi
exec .venv/bin/python -u -m scripts.live_v6 "$@"
