#!/bin/bash
set -euo pipefail
source ./scripts/start_env.sh
exec 8>>logs/setup.lock
flock 8
if [[ ! -x .venv/bin/python ]]; then
  /usr/bin/python3 -IB -m venv --copies --without-pip .venv
fi
if ! ./.venv/bin/python -IB -m pip --version >/dev/null 2>&1; then
  ./.venv/bin/python -IB scripts/bootstrap.py
fi
# Install only missing locks. Keep MJLab managers apart from the native physics packages.
missing() {
  ./.venv/bin/python -IB - "$1" "$2" <<'PY'
import sys,importlib.metadata as md
from pathlib import Path
from re import sub
def key(s):return sub('[-_.]+','-',s).lower()
found={key(p.name):p.version for p in md.distributions(path=[sys.argv[2]])}
for line in Path(sys.argv[1]).read_text().splitlines():
    if not line or line.startswith(('#','--')):continue
    k,v=line.split('==')
    if found.get(key(k))!=v:
        print('Need',line)
        sys.exit(0)
sys.exit(1)
PY
}
if missing requirements.txt .venv/lib/python3.10/site-packages; then
  PYTHONPATH="$PROJECT_ROOT" ./.venv/bin/python -m pip install --only-binary=:all: --no-deps -r requirements.txt
fi
if missing scripts/mjlab_requirements.txt .venv/mjlab; then
  PYTHONPATH="$PROJECT_ROOT" ./.venv/bin/python -m pip install --target .venv/mjlab --upgrade --no-deps --only-binary=:all: -r scripts/mjlab_requirements.txt
fi
PYTHONPATH="$PROJECT_ROOT" ./.venv/bin/python -m pip check
./.venv/bin/python -B -c 'import mujoco, torch, training.mjlab_bridge; print("Ready",mujoco.__version__,torch.__version__)'
