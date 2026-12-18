# Source this file only from the project root.
set -euo pipefail
test "$(pwd -P)" = /home/zyl/EmbodiedProjects/R1_HomeManipulation || { echo "Unexpected working directory." >&2; exit 2; }
/usr/bin/python3 -IBS - <<'PY'
import sys,os
sys.path.insert(0,os.getcwd())
from scripts.safety import prepare
prepare()
PY
source ./runtime.env
