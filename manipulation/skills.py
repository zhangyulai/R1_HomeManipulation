"""DLS reach, physical pickup, feedback-controlled unloading and safe retreat."""

import numpy as np
from controllers.locomotion import blend, rot
from controllers.gripper import CFG
from controllers.arm_ik import INSPECT_LEFT, MIRROR
from simulation.environment import Segment
from simulation.scene_builder import TASK
from tasks.state_machine import Fault

LIFT = 0.106
CARRY = np.array([0.276, -0.20, 0.872])


def local(goal, p):
    return np.r_[goal[:2] + rot(goal[2]) @ p[:2], p[2]]


class Manipulation:
    def __init__(self, r, state, vision):
        self.vision = vision
        self.r = r
        self.s = state
        self.g = r.grip

    def path(self, target, seconds, update=None, left_goal=None):
        r = self.r
        ts = blend(np.linspace(0, 1, round(seconds * 50) + 1))
        poses = list(r.arm.path(r.q, [target(t) for t in ts]))
        if left_goal is not None:
            left = r.arm.iq[14:19]
            goal = left_goal(poses[-1])
            for q, t in zip(poses, ts, strict=True):
                q[left] = (1 - t) * r.q[left] + t * goal
        r.run(Segment(poses), r.phase, update)

    def pick(self, hold=5.0):
        r, s, g = self.r, self.s, self.g
        s.begin("PRE_GRASP")
        if not s.stable() or not r.contact[0]:
            raise Fault("base or target not stable")
        xyz = self.vision.acquire(r.d, TASK["table_A"])
        goal = np.array(TASK["pick"])
        base = r.arm.inspect(goal, x=-0.043)
        base[35:37] = [0.31, -0.26]
        r.arm.solve(base, xyz, 0.0)
        pre = r.arm.solve(base, xyz, 0.105)
        ready = r.arm.solve(base, [0.213, -0.23, 0.802], 0.0, 0.02)
        r.move(ready, 1.15, r.phase)
        r.move(pre, 0.90, r.phase)
        s.finish(
            0.093 < np.linalg.norm(r.tcp - xyz) < 0.118 and r.contact[0], "10 cm behind the can"
        )
        s.begin("OPEN_GRIPPER")
        r.hold(0.46, r.phase, lambda t: g.set_gripper_width("right", 0.038 + 0.046 * blend(t)))
        g.open_gripper("right")
        s.finish(
            s.verify(lambda: g.get_gripper_width("right") > 0.082), "measured opening above 82 mm"
        )
        s.begin("APPROACH_CAN")
        pre_xyz = xyz.copy()
        xyz = self.vision.refine(r.d)
        self.path(lambda t: (pre_xyz * (1 - t) + xyz * t, 0.105 * (1 - t), 0.0), 1.0)
        seen = self.vision.confirm(r.d, xyz)
        err = np.linalg.norm(seen - r.tcp)
        s.finish(
            err < 0.007 and r.contact[0], "centred on the current can position", error_m=float(err)
        )
        s.begin("CLOSE_GRIPPER")
        r.hold(0.6, r.phase, lambda t: g.set_gripper_width("right", 0.084 - 0.06 * blend(t)))
        s.finish(
            s.verify(lambda: g.get_grasp_status("right")),
            "bilateral normal force and consistent width",
        )
        s.begin("VERIFY_GRASP")
        r.hold(0.24, r.phase)
        s.finish(
            all(min(row["force"]) > 2 and 0.060 < row["width"] < 0.071 for row in r.log[-10:]),
            "both pads loaded for 200 ms",
        )
        r.slip0 = r.rel.copy()
        r.carrying = True
        s.begin("LIFT_CAN")
        self.path(
            lambda t: (xyz + [0.0, 0.0, LIFT * t], 0.0, 0.035 * t),
            1.24,
            lambda t: setattr(r, "load", 0.35 * blend(t * 4)),
        )
        r.hold(hold, r.phase)
        held = r.log[-round(hold * 50) :]
        lift = min(row["can"][2] for row in held) - xyz[2]
        s.finish(
            lift >= 0.08
            and all(
                not row["table"][0] and min(row["force"]) > 1.2 and row["tilt"] < 15.0
                for row in held
            ),
            "lift and continuous two-finger support",
            lift_m=float(lift),
            hold_s=hold,
        )
        s.begin("CARRY_POSE")
        self.path(
            lambda t: ((xyz + [0.0, 0.0, LIFT]) * (1 - t) + CARRY * t, 0.0, 0.035 + 0.055 * t),
            1.4,
            left_goal=lambda end: MIRROR * end[r.arm.iq[19:24]],
        )
        level = r.q.copy()
        level[35:37] = [0.185, -0.07]
        r.move(level, 0.48, r.phase)
        s.finish(
            g.get_grasp_status("right") and s.stable() and np.linalg.norm(r.canpos - CARRY) < 0.012,
            "load secured and arms within carrying envelope",
        )

    def place(self):
        r, s, g = self.r, self.s, self.g
        target = np.array(TASK["target"])
        goal = np.array(TASK["place"])
        s.begin("PRE_PLACE")
        if not s.stable() or not g.get_grasp_status("right"):
            raise Fault("not ready for placement")
        ready = r.q.copy()
        ready[35:37] = [0.31, -0.26]
        r.move(ready, 0.46, r.phase)
        start = local(goal, CARRY)
        self.path(
            lambda t: ((target + [0.0, 0.0, LIFT]) * t + start * (1 - t), 0.0, 0.09 - 0.055 * t),
            1.4,
            left_goal=lambda end: INSPECT_LEFT,
        )
        s.finish(
            np.linalg.norm(r.canpos - target - [0, 0, LIFT]) < 0.015,
            "hover within 15 mm of intended point",
        )
        s.begin("LOWER_CAN")
        self.path(
            lambda t: (target + [0.0, 0.0, LIFT * (1 - t) - 0.00085 * t], 0.0, 0.035 * (1 - t)), 1.6
        )
        if not r.contact[1]:
            for i in range(3):
                lower = r.arm.solve(r.q, target - [0.0, 0.0, 0.00125 + 0.00045 * i])
                r.move(lower, 0.14, r.phase)
                if r.contact[1]:
                    break
        s.finish(r.contact[1] and r.tilt < 10.0, "can supported by table B")
        s.begin("VERIFY_TABLE_CONTACT")
        r.hold(0.16, r.phase, lambda t: setattr(r, "load", 0.35 * (1 - blend(t))))
        r.load = 0.0
        s.finish(
            s.verify(lambda: all(x["table"][1] for x in r.log[-5:])) and r.tilt < 10.0,
            "contact persisted during load transfer",
        )
        s.begin("RELEASE_CAN")

        def release(t):
            if not r.contact[1] and t < 0.12:
                raise Fault("worktop support lost")
            g.set_gripper_force("right", CFG["force"] * (1 - blend(t * 2.5)))
            g.set_gripper_width("right", 0.024 + 0.060 * blend((t - 0.1) / 0.8))

        r.carrying = False
        r.slip0 = None
        r.hold(0.6, r.phase, release)
        g.set_gripper_force("right", CFG["force"])
        s.finish(
            r.contact[1] and max(r.log[-1]["force"]) < 0.01 and g.get_gripper_width("right") > 0.08,
            "fully open and detached",
        )
        s.released = True
        s.begin("RETRACT_ARM")
        self.path(lambda t: (target, 0.105 * t, 0.0), 1.0)
        # Recheck while the wrists still see the worktop, then lower both arms.
        r.move(r.arm.inspect(goal), 0.9, r.phase)
        measured = self.vision.confirm_placement(r.d, TASK["table_B"])
        r.move(
            r.arm.stand(goal, x=-0.066),
            1.24,
            r.phase,
            lambda t: g.set_gripper_width("right", 0.084 - 0.046 * blend(t)),
        )
        s.finish(
            r.contact[1] and np.linalg.norm(r.tcp - r.canpos) > 0.2, "hand clear and can supported"
        )
        s.begin("FINAL_STAND")
        r.hold(3.24, r.phase)

        def done():
            logs = r.log[-151:]
            return s.stable(3.0) and all(
                row["table"][1]
                and row["tilt"] < 10.0
                and np.linalg.norm(row["qvel"][-6:-3]) < 0.005
                and np.linalg.norm(row["qvel"][-3:]) < 0.08
                and max(row["force"]) < 0.02
                and np.linalg.norm(row["can"] - target) < 0.10
                for row in logs
            )

        s.finish(
            np.linalg.norm(measured - target) < 0.10 and s.verify(done, 0.72),
            "three continuous seconds of quiet double stance and independent can support",
        )
