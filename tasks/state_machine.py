"""Guarded task transitions. A failed guard does not authorize a later release."""

import numpy as np
from enum import Enum
from controllers.locomotion import DT

LIMITS = {
    "INIT": 1,
    "STAND": 2.5,
    "NAVIGATE_TO_TABLE_A": 11,
    "ALIGN_TABLE_A": 3,
    "PRE_GRASP": 4,
    "OPEN_GRIPPER": 1.3,
    "APPROACH_CAN": 2,
    "CLOSE_GRIPPER": 1.5,
    "VERIFY_GRASP": 1,
    "LIFT_CAN": 8,
    "CARRY_POSE": 3,
    "TURN_TO_TARGET": 15,
    "NAVIGATE_TO_TABLE_B": 25,
    "ALIGN_TABLE_B": 4,
    "PRE_PLACE": 3,
    "LOWER_CAN": 3,
    "VERIFY_TABLE_CONTACT": 1.2,
    "RELEASE_CAN": 2,
    "RETRACT_ARM": 5,
    "FINAL_STAND": 5,
    "SUCCESS": 1,
    "FAILURE": 1,
}


class Fault(RuntimeError):
    pass


class Monitor:
    limits = LIMITS
    floor_limit = 0.77

    def __init__(self, r):
        self.r = r
        r.monitor = self.check
        self.events = []
        self.achieved = set()
        self.begin("INIT")
        self.loss = 0
        self.dropped = False
        self.fell = False
        self.released = False
        self.failure = None

    def begin(self, state):
        if (
            self.events
            and not self.events[-1]["ok"]
            and not (state == "RETRY_GRASP" and self.events[-1].get("aborted"))
        ):
            raise Fault("pending state " + self.r.phase)
        self.r.phase = state
        self.events.append(dict(state=state, start=float(self.r.d.time), ok=False))

    def check(self):
        r = self.r
        if r.d.time - self.events[-1]["start"] > self.limits[r.phase] + 1e-6:
            raise Fault("timeout " + r.phase)
        if not np.isfinite(r.d.qpos).all() or not np.isfinite(r.d.qvel).all():
            raise Fault("nonfinite integration")
        if r.d.qpos[2] < 0.5 or r.d.xmat[1, 8] < 0.65:
            self.fell = True
            raise Fault("fall")
        if r.bad:
            raise Fault("unexpected environment contact")
        if r.carrying and r.phase not in ("RELEASE_CAN", "VERIFY_TABLE_CONTACT"):
            row = r.log[-1]
            self.loss = 0 if min(row["force"]) > 1.2 else self.loss + 1
            if (
                self.loss > 3
                or row["slip"] > 0.016
                or row["tilt"] > 14.95
                or r.canpos[2] < self.floor_limit
            ):
                self.dropped = bool(self.loss > 3 or r.canpos[2] < self.floor_limit)
                raise Fault("grasp lost or outside tilt / slip envelope")

    def finish(self, condition, detail, **metrics):
        if not condition:
            raise Fault(detail)
        ev = self.events[-1]
        ev.update(end=float(self.r.d.time), ok=True, check=detail, **metrics)
        self.achieved.add(ev["state"])

    def fail(self, reason):
        self.failure = f"{self.r.phase}: {reason}"
        self.events[-1].update(end=float(self.r.d.time), fault=str(reason))
        self.events.append(dict(state="FAILURE", end=float(self.r.d.time), ok=False))
        self.r.phase = "FAILURE"

    def stable(self, window=0.24):
        logs = self.r.log[-int(round(window / DT)) :]
        return len(logs) >= int(round(window / DT)) and all(
            all(x["feet"])
            and np.linalg.norm(x["qvel"][:3]) < 0.04
            and np.linalg.norm(x["qvel"][3:6]) < 0.10
            for x in logs
        )

    def verify(self, fn, maximum=0.45):
        if fn():
            return True
        for _ in range(round(maximum / DT)):
            self.r.hold(DT, self.r.phase)
            if fn():
                return True
        return False
