"""Camera selection, multi-instance association, servoing, and supported transfer."""

import numpy as np
from controllers.locomotion import blend
from controllers.arm_ik import Arm, MIRROR
from controllers.gripper import CFG
from manipulation.tabletop import SelectAndCarry
from manipulation.skills import LIFT, local
from simulation.environment import Segment
from tasks.state_machine import Fault
from vision.camera import Cameras
from vision.detector import NotFound
from .survey import survey, wrist
from .planning import folded, reach, ZC


class Perception:
    def __init__(self, m, net, archive):
        self.net = net
        self.camera = Cameras(m)
        self.events = []
        self.images = []
        self.archive = archive
        self.targets = {}
        self.override = None

    def observe(self, d, cam, stage):
        f = self.camera.capture(d, cam + "_camera")
        if self.override:
            f = self.override(f, stage)
        self.events.append(dict(t=round(d.time, 5), camera=cam, stage=stage, target=self.name))
        if self.archive:
            self.images.append(f)
        return f

    def scan(self, d, stage, table="A"):
        f = self.observe(d, "head", stage)
        hits = survey(f, self.net, table)
        self.events[-1]["objects"] = hits
        return hits

    def head(self, d, desk="A", stage="acquire"):
        hits = self.scan(d, stage, desk)
        prior = self.destination if desk == "B" else self.hit["xyz"]
        pts = [np.array(x["xyz"]) for x in hits if x["name"] == self.name]
        if not pts:
            raise NotFound("no head detection")
        p = min(pts, key=lambda p: np.linalg.norm(p - prior))
        if np.linalg.norm(p - prior) > 0.045:
            raise NotFound("unexpected instance")
        return p

    def wrist(self, d, side, prior, stage):
        f = self.observe(d, side + "_wrist", stage)
        value = wrist(f, self.name, prior, self.hit["yaw"])
        self.events[-1]["xyz"] = value.tolist()
        return value


class Transfer(SelectAndCarry):
    def __init__(self, r, s, vision, plan, b):
        super().__init__(r, s, vision)
        self.dock = np.array(plan["station"])
        self.b = b
        self.sign = 1 if r.side == "left" else -1
        self.carry = np.array([0.240, self.sign * 0.238, ZC])
        self.destination = local(
            self.b,
            np.array(
                [
                    {"apple": 0.382, "cup": 0.400}.get(self.name, 0.42),
                    self.sign * 0.20,
                    0.74 + self.height / 2,
                ]
            ),
        )
        self.vision.destination = self.destination
        self.pitch = -0.067 if self.name == "apple" else 0.0
        self.approach_plan = plan

    def acquire(self):
        if self.retries:
            xyz = self.vision.head(self.r.d, "A", "reacquire")
        else:
            xyz = np.array(self.vision.hit["xyz"])
        self.ready, self.pre = reach(self.r.arm, self.approach_plan, xyz + self.offset)
        return xyz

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
                points.append((point + self.offset, 0.105 * (1 - blend(t)), self.pitch))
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
        r.move(folded(r.arm, self.dock), 0.8, r.phase)
        r.hold(0.16, r.phase)

    def pick(self, hold=5.0):
        s, r, g = self.s, self.r, self.g
        while True:
            s.begin("PRE_GRASP")
            if not s.stable() or not r.contact[0]:
                raise Fault("Unstable stand or target")
            xyz = self.acquire()
            side = r.side
            r.move(self.ready, 1.42, r.phase)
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

                self.path(
                    lambda t: (tip + [0.0, 0.0, LIFT * t], 0.0, self.pitch * (1 - t) + 0.035 * t),
                    1.24,
                    lift_update,
                )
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
        # First gain clearance, then unwind the waist while bringing the
        # forearm back. The opposite hand stays tucked at chest height.
        goal = folded(r.arm, self.dock)
        r.move(goal, 1.62, r.phase)
        r.hold(0.36, r.phase)
        s.finish(g.get_grasp_status(side) and s.stable(), "ready for transport")

    def place(self):
        s, r, g = self.s, self.r, self.g
        tip = self.destination + self.offset
        goal = self.b
        side = r.side
        s.begin("PRE_PLACE")
        if not s.stable() or not g.get_grasp_status(side):
            raise Fault("No secure load")
        ready = r.q.copy()
        ready[35:37] = [0.31, 0.26 * self.sign]
        r.move(ready, 0.46, r.phase)
        start = local(goal, self.carry)
        self.path(
            lambda t: ((tip + [0, 0, LIFT]) * t + start * (1 - t), 0.0, 0.056 - 0.021 * t), 1.4
        )
        s.finish(
            np.linalg.norm(r.canpos - self.destination - [0, 0, LIFT]) < 0.023,
            "hover above destination",
        )
        s.begin("LOWER_CAN")
        self.path(
            lambda t: (
                tip + [0.0, 0.0, LIFT * (1 - t) - 0.00085 * t],
                0.0,
                0.035 * (1 - t) + self.pitch * t,
            ),
            1.60,
        )
        for i in range(4):
            if r.contact[1]:
                break
            r.move(
                r.arm.solve(r.q, tip - [0.0, 0.0, 0.00125 + 0.00045 * i], pitch=self.pitch),
                0.14,
                r.phase,
            )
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
        self.path(lambda t: (tip, 0.105 * t, self.pitch), 1.0)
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
