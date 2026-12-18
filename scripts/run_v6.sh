#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
[[ "$(pwd -P)" == "/home/zyl/EmbodiedProjects/R1_HomeManipulation" ]] || exit 2
source ./runtime.env
if [[ ! -x .venv/bin/python ]]; then
    bash scripts/setup.sh
fi
case "${1:-}" in
  relay|newrelay)
    module="$1"; shift
    if [[ $# == 0 ]]; then
        set -- --name "run$(date +%s)"
    fi
    if [[ $# == 1 && "$1" == "--help" ]]; then
        exec .venv/bin/python -m "v6.$module" --help
    fi
    [[ $# == 2 && "$1" == "--name" && "$2" =~ ^[a-z][a-z0-9]{0,16}$ ]] || exit 2
    [[ ! -e "outputs/traces/v6_${module}_${2}.ctrl.part" ]] || { echo 'Reserved motor stream, choose a fresh --name' >&2; exit 2; }
    exec .venv/bin/python -u -m "v6.$module" "$@" ;;
  campaign|inspect|audit|film|marathon|relay_interrupt|relay_verify|newrelay_verify|clutter_eval|clutter_verify|clutter_page|clutter_test|crowd_campaign|crowd_verify|crowd_page|report|page|test_page|verify|retest)
    module="$1"; shift
    exec .venv/bin/python -u -m "v6.$module" "$@" ;;
  *) exec .venv/bin/python -u -m v6.cli "$@" ;;
esac
