"""Bimanual candidate checks, vision-servoed reach and contact-confirmed release."""

import numpy as np
import mujoco as mj
from controllers.arm_ik import Arm, INSPECT_LEFT, MIRROR
from controllers.gripper import CFG
from controllers.locomotion import blend
from manipulation.skills import Manipulation, local, LIFT
from simulation.environment import Segment
from simulation.scene_builder import TASK
from simulation.tabletop import SPECS
from vision.detector import NotFound
from tasks.state_machine import Fault


class SelectAndCarry(Manipulation):
    def __init__(self, r, s, vision):
        super().__init__(r, s, vision)
        self.name = vision.name
        self.width, self.height, self.mass = SPECS[self.name]
        # Keep the pad springs just below saturation. A common force clamp on
        # both pads loses the restoring force against lateral walking drift.
        self.closed = 2 * self.width - 2 * 13.5 / CFG["kp"]
        self.offset = np.array([0.0, 0.0, 0.007 if self.name == "apple" else 0.0])
        self.candidates = []
        self.choice = None
        self.destination = np.array(TASK["target"])
        self.retries = []
        self.updates = []
        self.fault_hook = None
        self.on_lift = None

    def plan(self, xyz):
        options = []
        tip = xyz + self.offset
        for side, sign in [("right", -1), ("left", 1)]:
            arm = Arm(self.r.m, side)
            row = dict(side=side, feasible=False)
            self.candidates.append(row)
            # Weight shift over fixed feet. Lower, shorter items require extra reach.
            bias = {"apple": 0.380, "cup": 0.402, "bottle": 0.42}.get(self.name, 0.408)
            dx = np.clip(tip[0] - bias, -0.015, 0.023)
            dy = np.clip(tip[1] - sign * 0.205, -0.038, 0.038)
            trials = [(dx, dy), (min(0.024, dx + 0.013), dy), (dx, 0.0)]
            if self.name == "box":
                trials += [(dx, y) for y in np.linspace(-0.04, 0.04, 5)]
            best = np.inf
            for x, y in trials:
                base = arm.stand(np.array(TASK["pick"]), x=-0.043 + x, y=y)
                base[arm.other] = INSPECT_LEFT if side == "right" else MIRROR * INSPECT_LEFT
                base[35:37] = [0.31, 0.26 * sign]
                try:
                    ready = arm.solve(base, [0.213, sign * 0.23, 0.802], pitch=0.02)
                    pre = arm.solve(base, tip, 0.105)
                    grip = arm.solve(base, tip)
                    mat = arm.d.xmat[self.r.m.site_bodyid[arm.site]].reshape(3, 3)
                    phi = float(np.arctan2(mat[1, 0], mat[0, 0]))
                    top = arm.solve(base, tip + [0.0, 0.0, LIFT], pitch=0.035)
                except ValueError:
                    row.setdefault("reject", "No collision-free reach within joint limits")
                    continue
                # Reject crossing the parked wrist and nearby detections along
                # the swept volume. Only RGB-D estimates enter this filter.
                tcp = []
                for pose in (ready, pre, grip, top):
                    arm.d.qpos[:] = pose
                    mj.mj_fwdPosition(self.r.m, arm.d)
                    tcp.append(arm.d.site_xpos[arm.site].copy())
                line = np.linspace(tcp[1], tcp[2], 10)
                clearance = min(
                    [
                        float(np.min(np.linalg.norm(line[:, :2] - np.array(other[:2]), axis=1)))
                        for other in self.vision.obstacles
                    ]
                    + [1.0]
                )
                if sign * tip[1] < 0.06 or clearance < 0.115:
                    row["reject"] = "Cross-body path or nearby object"
                    continue
                margin = float(
                    min(
                        min(np.minimum(q[arm.axes] - arm.lo, arm.hi - q[arm.axes]))
                        for q in [pre, grip, top]
                    )
                )
                score = (
                    abs(phi) * (12 if self.name == "box" else 0.12)
                    + abs(y) * 0.7
                    + abs(x)
                    + 0.004 / (0.02 + margin)
                    + 0.01 / clearance
                )
                if score < best:
                    best = score
                    row.update(
                        feasible=True,
                        score=float(score),
                        yaw_rad=phi,
                        clearance_m=clearance,
                        min_joint_margin=margin,
                    )
                    row.pop("reject", None)
                    options.append((score, arm, sign, ready, pre))
                if self.name != "box":
                    break
        if not options:
            raise NotFound("No feasible arm")
        _, arm, self.sign, self.ready, self.pre = min(options, key=lambda item: item[0])
        self.choice = arm.side
        self.r.select(arm)
        self.passive = INSPECT_LEFT if self.choice == "right" else MIRROR * INSPECT_LEFT
        self.carry = np.array([0.276, self.sign * 0.2, 0.872])
        forward = {"apple": 0.382, "cup": 0.400}.get(self.name, 0.42)
        self.destination = local(
            np.array(TASK["place"]), np.array([forward, self.sign * 0.20, 0.74 + self.height / 2])
        )

    def retry(self, reason):
        if len(self.retries) >= 2:
            raise Fault("Retry limit: " + str(reason))
        self.retries.append(
            dict(time_s=round(self.r.d.time, 6), phase=self.r.phase, reason=str(reason))
        )

    def acquire(self):
        while True:
            try:
                xyz = self.vision.head(self.r.d)
                self.plan(xyz)
                return xyz
            except NotFound as exc:
                self.retry(exc)
                self.r.hold(0.20, self.r.phase)

    def track(self, prior, stage):
        r = self.r
        try:
            return self.vision.wrist(r.d, r.side, prior, stage)
        except NotFound as exc:
            self.retry(exc)
            r.hold(0.12, r.phase)
            fresh = self.vision.head(r.d, stage="reacquire")
            return self.vision.wrist(r.d, r.side, fresh, stage)

    def servo(self, xyz):
        # 10 Hz visual updates, 50 Hz IK with a continuously blended correction.
        # The endpoint is re-estimated before every block of five servo samples.
        r = self.r
        for k in range(10):
            seen = self.track(xyz, "approach")
            new = xyz + 0.76 * (seen - xyz)
            self.updates.append(
                dict(
                    t=round(r.d.time, 6),
                    before=xyz.tolist(),
                    measured=seen.tolist(),
                    command=new.tolist(),
                )
            )
            points = []
            for j in range(6):
                t = (5 * k + j) / 50
                point = xyz + (new - xyz) * blend(j / 5)
                points.append((point + self.offset, 0.105 * (1 - blend(t)), 0.0))
            qs = list(r.arm.path(r.q, points))
            r.run(Segment(qs), r.phase)
            xyz = new
        probe = self.track(xyz, "before_close")
        if np.linalg.norm(probe + self.offset - r.tcp) > 0.0055:
            raise NotFound("Changed target before closure")
        self.vision.targets["approach"] = xyz.tolist()
        return xyz

    def safe_retreat(self):
        r = self.r
        if not r.contact[0]:
            raise Fault("Lost support outside the recoverable worktop")
        start = self.g.get_gripper_width(r.side)
        self.g.set_gripper_force(r.side, CFG["force"])
        r.hold(
            0.35,
            r.phase,
            lambda u: self.g.set_gripper_width(r.side, start + (0.084 - start) * blend(u)),
        )
        self.g.open_gripper(r.side)
        r.move(self.pre, 0.85, r.phase)
        r.move(self.ready, 0.78, r.phase)
        r.move(r.arm.inspect(np.array(TASK["pick"])), 0.8, r.phase)
        r.hold(0.16, r.phase)

    def pick(self, hold=5.0):
        s, r, g = self.s, self.r, self.g
        while True:
            s.begin("PRE_GRASP")
            if not s.stable() or not r.contact[0]:
                raise Fault("Unstable stand or target")
            xyz = self.acquire()
            side = r.side
            r.move(self.ready, 1.15, r.phase)
            r.move(self.pre, 0.90, r.phase)
            s.finish(np.linalg.norm(r.tcp - xyz) < 0.12 and r.contact[0], "RGB-D reach pose")
            s.begin("OPEN_GRIPPER")
            width = g.get_gripper_width(side)
            r.hold(
                0.46,
                r.phase,
                lambda t: g.set_gripper_width(side, width + (0.084 - width) * blend(t)),
            )
            g.open_gripper(side)
            s.finish(s.verify(lambda: g.get_gripper_width(side) > 0.082), "gripper ready")
            s.begin("APPROACH_CAN")
            try:
                xyz = self.servo(xyz)
                s.finish(r.contact[0], "online tracking converged")
                s.begin("CLOSE_GRIPPER")
                if self.fault_hook:
                    self.fault_hook(self)
                r.hold(
                    0.60,
                    r.phase,
                    lambda t: g.set_gripper_width(side, 0.084 - (0.084 - self.closed) * blend(t)),
                )
                if not s.verify(lambda: g.get_grasp_status(side), 0.18):
                    raise NotFound("Empty grasp or insufficient bilateral contact")
                s.finish(True, "both pads in contact")
                s.begin("VERIFY_GRASP")
                r.hold(0.24, r.phase)
                if min(min(e["force"]) for e in r.log[-10:]) < 2:
                    raise NotFound("Grip slipped while on table")
                s.finish(True, "sustained grasp")
                r.slip0 = r.rel.copy()
                r.carrying = True
                s.loss = 0
                s.begin("LIFT_CAN")
                tip = xyz + self.offset

                def lift_update(t):
                    r.load = self.mass * blend(t * 4)
                    if self.on_lift:
                        self.on_lift(self, t)

                self.path(lambda t: (tip + [0.0, 0.0, LIFT * t], 0.0, 0.035 * t), 1.24, lift_update)
                r.hold(hold, r.phase)
                break
            except NotFound as exc:
                self.retry(exc)
                r.carrying = False
                r.slip0 = None
                r.load = 0.0
                # This attempt is over. Do not mark a failed guard as achieved.
                s.events[-1].update(end=float(r.d.time), aborted=True, retry=str(exc))
                s.begin("RETRY_GRASP")
                self.safe_retreat()
                s.finish(True, "retracted to new observation")
        held = r.log[-round(hold * 50) :]
        lift = min(e["can"][2] for e in held) - xyz[2]
        s.finish(
            lift >= 0.08 and all(not e["table"][0] and min(e["force"]) > 1.2 for e in held),
            "physical lift and hold",
            lift_m=float(lift),
            hold_s=hold,
        )
        s.begin("CARRY_POSE")
        self.path(
            lambda t: ((tip + [0, 0, LIFT]) * (1 - t) + self.carry * t, 0.0, 0.035 + 0.055 * t),
            1.4,
            left_goal=None,
        )
        # Return the pelvis to the nominal centre and mirror the loaded arm.
        goal = r.arm.inspect(np.array(TASK["pick"]), x=-0.043)
        goal = r.arm.solve(goal, self.carry, pitch=0.09)
        goal[r.arm.other] = MIRROR * goal[r.arm.axes]
        goal[35:37] = [0.185, 0.07 * self.sign]
        r.move(goal, 0.72, r.phase)
        r.hold(0.36, r.phase)
        s.finish(g.get_grasp_status(side) and s.stable(), "ready for transport")

    def place(self):
        s, r, g = self.s, self.r, self.g
        tip = self.destination + self.offset
        goal = np.array(TASK["place"])
        side = r.side
        s.begin("PRE_PLACE")
        if not s.stable() or not g.get_grasp_status(side):
            raise Fault("No secure load")
        ready = r.q.copy()
        ready[35:37] = [0.31, 0.26 * self.sign]
        r.move(ready, 0.46, r.phase)
        start = local(goal, self.carry)
        self.path(
            lambda t: ((tip + [0, 0, LIFT]) * t + start * (1 - t), 0.0, 0.09 - 0.055 * t), 1.4
        )
        s.finish(
            np.linalg.norm(r.canpos - self.destination - [0, 0, LIFT]) < 0.023,
            "hover above destination",
        )
        s.begin("LOWER_CAN")
        self.path(
            lambda t: (tip + [0.0, 0.0, LIFT * (1 - t) - 0.00085 * t], 0.0, 0.035 * (1 - t)), 1.60
        )
        for i in range(4):
            if r.contact[1]:
                break
            r.move(r.arm.solve(r.q, tip - [0.0, 0.0, 0.00125 + 0.00045 * i]), 0.14, r.phase)
        s.finish(r.contact[1] and r.tilt < 10.0, "table B contact")
        s.begin("VERIFY_TABLE_CONTACT")
        r.hold(0.16, r.phase, lambda t: setattr(r, "load", self.mass * (1.0 - blend(t))))
        r.load = 0.0
        s.finish(all(e["table"][1] for e in r.log[-5:]), "persistent table support")
        s.begin("RELEASE_CAN")
        r.carrying = False
        r.slip0 = None

        def release(t):
            if t < 0.12 and not r.contact[1]:
                raise Fault("Premature release")
            g.set_gripper_force(side, CFG["force"] * (1 - blend(t * 2.5)))
            g.set_gripper_width(side, self.closed + (0.084 - self.closed) * blend((t - 0.1) / 0.69))

        r.hold(0.60, r.phase, release)
        g.set_gripper_force(side, CFG["force"])
        s.finish(
            r.contact[1] and max(r.log[-1]["force"]) < 0.01 and g.get_gripper_width(side) > 0.08,
            "unloaded",
        )
        s.released = True
        s.begin("RETRACT_ARM")
        self.path(lambda t: (tip, 0.105 * t, 0.0), 1.0)
        r.move(r.arm.inspect(goal), 0.90, r.phase)
        while True:
            try:
                measured = self.vision.head(r.d, "B", "after_release")
                break
            except NotFound as exc:
                self.retry(exc)
                r.hold(0.16, r.phase)
        r.move(
            r.arm.stand(goal, x=-0.066),
            1.24,
            r.phase,
            lambda t: g.set_gripper_width(side, 0.084 - 0.046 * blend(t)),
        )
        s.finish(r.contact[1] and np.linalg.norm(r.tcp - r.canpos) > 0.2, "clear of table")
        s.begin("FINAL_STAND")
        r.hold(3.24, r.phase)
        vc = r.m.jnt_dofadr[r.m.joint(self.name + "_free").id]

        def done():
            return s.stable(3.0) and all(
                e["table"][1]
                and e["tilt"] < 10
                and np.linalg.norm(e["qvel"][vc : vc + 3]) < 0.005
                and np.linalg.norm(e["qvel"][vc + 3 : vc + 6]) < 0.08
                and max(e["force"]) < 0.02
                and np.linalg.norm(e["can"] - self.destination) < 0.03
                for e in r.log[-151:]
            )

        s.finish(
            np.linalg.norm(measured - self.destination) < 0.03 and s.verify(done, 0.72),
            "three stable seconds",
        )
