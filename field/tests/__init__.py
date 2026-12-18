"""Independent V4 diagnostics run from the project root after source ./runtime.env.

python -m field.tests.check       # Audit archived evidence without a simulator.
python -m field.tests.odometry    # V3 replay with IMU and noisy, pose-blind images.
python -m field.tests.loop        # Physical return trip and a pose estimation fault.
python -m field.tests.planes      # Passive views and independent ray-box tests.

Reproduction outputs use .tmp/field/reproduced/ and leave archived reports intact.
"""

import json
from scripts.safety import inside


def save(name, obj):
    folder = inside(".tmp/field/reproduced")
    folder.mkdir(parents=True, exist_ok=True)
    path = inside(folder / (name + ".json"))
    tmp = inside(str(path) + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(path)
