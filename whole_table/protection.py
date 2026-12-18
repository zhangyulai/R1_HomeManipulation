"""Reject candidate approaches by forward kinematics before committing to footsteps.

All obstacle poses below are estimates from this visit's camera frames. 'probe'
is private scratch data. It has no reference to the integrator's MjData.
"""

import numpy as np
import mujoco as mj
from controllers.arm_ik import Arm
from simulation.tabletop import SPECS
from tasks.state_machine import Fault
from .planning import folded, reach
from .mission import Mission
from .world import Guard
from vision.detector import NotFound


def observed_scene(frames):
    seen = []
    for item in frames[::-1]:
        if item["stage"] not in ("survey", "search"):
            break
        for hit in item["objects"]:
            if all(np.linalg.norm(np.subtract(hit["xyz"], h["xyz"])) > 0.04 for h in seen):
                seen.append(hit)
        if item["stage"] == "survey":
            break
    return seen


def screen(m, hit, seen, plan):
    arm = Arm(m, plan["side"])
    probe = arm.d
    pt = np.asarray(hit["xyz"])
    apple = hit["name"] == "apple"
    tip = pt + [0.0, 0.0, 0.007 if apple else 0.0]
    goal = np.array(plan["station"])
    start = folded(arm, goal)
    try:
        high, pre = reach(arm, plan, tip)
        closing = list(
            arm.path(pre, [(tip, t, -0.067 if apple else 0.0) for t in np.linspace(0.105, 0, 13)])
        )
        top = list(
            arm.path(
                closing[-1],
                [
                    (
                        tip + [0.0, 0.0, 0.106 * t],
                        0.0,
                        (-0.067 if apple else 0.0) * (1 - t) + 0.035 * t,
                    )
                    for t in np.linspace(0, 1, 10)
                ],
            )
        )
    except ValueError:
        return "IK"
    # Each passive instance is represented by the corresponding collision
    # geometry. Only observed instances are placed on A in this scratch scene.
    probe.qpos[:] = m.qpos0
    for i, j in enumerate(np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)[1:]):
        probe.qpos[m.jnt_qposadr[j]] = 10 + i
    parked = set()
    for obj in seen:
        if np.linalg.norm(np.subtract(obj["xyz"], pt)) < 0.045:
            continue
        key = obj["name"]
        if key in parked:
            key += "2"
        if key in parked or mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, key + "_free") < 0:
            continue
        parked.add(key)
        a = m.joint(key + "_free").qposadr[0]
        yaw = obj["yaw"]
        probe.qpos[a : a + 7] = [*obj["xyz"], np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    pads = arm.iq[26:28] if arm.side == "left" else arm.iq[28:30]
    foot = m.geom("floor").id
    table = m.geom("table_A").id
    stationary = {m.geom(k + "_collision").id for k in parked}

    def segment(x, y):
        return np.linspace(x, y, 21)

    for samples, width in [
        (segment(start, high), 0.019),
        (segment(high, pre), 0.019),
        (closing, 0.042),
        (top, SPECS[hit["name"]][0]),
        (segment(top[-1], start), SPECS[hit["name"]][0]),
    ]:
        for q in samples:
            probe.qpos[:37] = q[:37]
            probe.qpos[pads] = width
            mj.mj_fwdPosition(m, probe)
            for a, b in probe.contact.geom:
                if foot in (a, b) or (table in (a, b) and (a in stationary or b in stationary)):
                    continue
                return " / ".join(m.geom(j).name or m.body(m.geom_bodyid[j]).name for j in (a, b))
    return None


class LiftGuard(Guard):
    def check(self):
        r = self.r
        # A low, failed lift can return to the worktop in less than a tenth
        # of a second. Halt upward motion at the first sustained force loss.
        # Never use this branch during walking or at normal carrying height.
        if (
            r.phase == "LIFT_CAN"
            and r.carrying
            and not r.bad
            and r.tilt < 8
            and min(r.log[-1]["force"]) < 1.2
            and (self.loss > 0 or r.log[-1]["slip"] > 0.011)
            and r.tcp[2] < 0.74 + SPECS[r.prop][1] / 2 + 0.026
        ):
            r.carrying = False
            r.load = 0.0
            r.hold(0.14, r.phase)
            if not r.contact[0] or r.tilt >= 8:
                self.dropped = True
                raise Fault("Loss without stable support")
            raise NotFound("Low lift lost grip, target settled back on A")
        super().check()


class CheckedMission(Mission):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.s = LiftGuard(self.r)

    def survey(self, name):
        _, options = super().survey(name)
        scene = observed_scene(self.vision.events)
        rejected = []
        for plan in options:
            why = screen(self.m, self.vision.hit, scene, plan)
            if why is None:
                self.legs[-1]["sweep_rejected"] = rejected
                return plan, options
            rejected.append(dict(plan=plan, reason=why))
        self.legs[-1]["sweep_rejected"] = rejected
        raise Fault("No collision-free approach in camera map")
