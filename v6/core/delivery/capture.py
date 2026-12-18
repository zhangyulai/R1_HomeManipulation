"""Record the true impaired inputs, 500 Hz actuator stream and 50 Hz integration states."""

import numpy as np
from unittest.mock import patch
from scripts.safety import inside
from scripts.check_media import digest, require
from v41 import sensors
from v51 import survey


def sensor(p):
    return inside(str(p).replace("/v41_", "/v54_"))


def trace(p):
    return inside(str(p).replace("/v51_", "/v54_"))


def capture(t, name):
    tmp = inside(".tmp/v54")
    tmp.mkdir(exist_ok=True)
    motor = tmp / (name + ".ctrl")
    prev = t.audit.previous
    with motor.open("wb") as f:

        def record(m, d):
            prev(m, d)
            f.write(d.ctrl.tobytes())

        with patch.object(t.audit, "previous", record), patch.object(
            sensors, "inside", sensor
        ):
            r = sensors.capture(t, name)
    require(digest(motor) == r["physics"]["controls_sha256"], "actuation mismatch")
    if r["success"]:
        with patch.object(survey, "inside", trace):
            survey.save(t, r, name)
        raw = np.memmap(motor, dtype=np.float64, mode="r", shape=(t.r.steps, t.m.nu))
        out = inside("outputs/traces/v54_" + name + "_controls.npy")
        np.save(out, raw, allow_pickle=False)
        del raw
        r["motor_sha256"] = digest(out)
    motor.unlink()
    return r
