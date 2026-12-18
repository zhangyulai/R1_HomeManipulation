"""Pure state initialization followed by motor-only split MuJoCo integration."""

import numpy as np
import mujoco as mj
from controllers.whole_body import WholeBody
from controllers.gripper import Grippers
from controllers.locomotion import DT, rot, blend, derivatives
from controllers.arm_ik import Arm
from simulation.scene_builder import TASK


class Segment:
    def __init__(self, q):
        self.q = np.asarray(q)
        yaw = np.unwrap(2 * np.arctan2(self.q[:, 6], self.q[:, 3]))
        self.v, self.a = derivatives(self.q, yaw)
        self.n = len(q)
        self.weight = np.full(self.n, 0.5)

    def sample(self, k):
        i = min(int(k), self.n - 2)
        r = min(k - i, 1.0)
        return tuple(
            arr[i] * (1 - r) + arr[i + 1] * r for arr in (self.q, self.v, self.a, self.weight)
        )


def joint_path(q1, q2, seconds):
    r = blend(np.linspace(0, 1, round(seconds / DT) + 1))[:, None]
    q = q1 + (q2 - q1) * r
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    return Segment(q)


class Robot:
    def __init__(self, m, q, can_pos=None, policy=None, target="can"):
        self.m = m
        self.d = d = mj.MjData(m)
        self.body = WholeBody(m)
        self.grip = Grippers(m, d)
        self.arm = Arm(m)
        self.prop = target
        self.side = "right"
        self.cq = m.joint(target + "_free").qposadr[0]
        self.can = m.geom(target + "_collision").id
        self.grip.can = self.can
        self.tables = [m.geom("table_" + s).id for s in "AB"]
        self.foot = [m.geom(s + "_foot").id for s in ("left", "right")]
        self.floor = m.geom("floor").id
        self.hand = m.site("right_gripper_tcp").id
        d.qpos[:] = q
        if can_pos is not None:
            d.qpos[self.cq : self.cq + 3] = can_pos
        mj.mj_forward(m, d)
        self.policy = policy
        self.q = q.copy()
        self.r = np.zeros(12)
        self.load = 0.0
        self.phase = "INIT"
        self.carrying = False
        self.reference = None
        self.start_foot = self.footcenter.copy()
        self.runs = 0
        self.peak_torque = np.zeros(m.nu)
        self.bad = []
        self.peak_collision = 0.0
        self.self_depth = 0.0
        self.slip0 = None
        self.log = []
        self.monitor = None
        self.observer = None
        self.last_v = np.zeros(3)
        self.moves = 0
        self.sample()

    @property
    def canpos(self):
        return self.d.qpos[self.cq : self.cq + 3]

    @property
    def tcp(self):
        return self.d.site_xpos[self.hand]

    @property
    def rel(self):
        return self.d.site_xmat[self.hand].reshape(3, 3).T @ (self.canpos - self.tcp)

    @property
    def footcenter(self):
        return self.d.site_xpos[self.body.si, :2].mean(axis=0)

    @property
    def tilt(self):
        return np.degrees(np.arccos(np.clip(self.d.body(self.prop).xmat[8], -1.0, 1.0)))

    def sense(self):
        contact = [False, False]
        support = [False, False]
        for c in self.d.contact:
            a, b = int(c.geom1), int(c.geom2)
            if self.can in (a, b):
                g = b if a == self.can else a
                if g in self.tables:
                    contact[self.tables.index(g)] = True
                continue
            if self.floor in (a, b) and (a in self.foot or b in self.foot):
                support[self.foot.index(b if a == self.floor else a)] = True
                continue
            if self.m.geom_bodyid[a] and self.m.geom_bodyid[b]:
                self.self_depth = max(self.self_depth, -c.dist)
                continue
            self.peak_collision = max(self.peak_collision, -c.dist)
            if len(self.bad) < 40:
                self.bad.append(
                    (
                        round(self.d.time, 4),
                        self.phase,
                        self.m.geom(a).name,
                        self.m.geom(b).name,
                        self.m.body(self.m.geom_bodyid[b]).name,
                        round(float(c.dist), 6),
                    )
                )
        self.support = support
        self.contact = contact

    def sample(self):
        self.sense()
        d = self.d
        force = self.grip.get_gripper_contact(self.side)
        vel = np.empty(6)
        mj.mj_objectVelocity(self.m, d, mj.mjtObj.mjOBJ_SITE, self.hand, vel, 0)
        acc = (vel[3:] - self.last_v) / DT
        self.last_v = vel[3:].copy()
        self.log.append(
            dict(
                wrist_acc=acc,
                wrist_omega=vel[:3],
                time=d.time,
                qpos=d.qpos.copy(),
                qvel=d.qvel.copy(),
                ctrl=d.ctrl.copy(),
                phase=self.phase,
                force=force,
                width=self.grip.get_gripper_width(self.side),
                tcp=self.tcp.copy(),
                rel=self.rel,
                can=self.canpos.copy(),
                tilt=self.tilt,
                table=self.contact,
                feet=self.support,
                stand_xy=self.footcenter,
                load=self.load,
                carry=self.carrying,
                residual=self.r.copy(),
                slip=0.0 if self.slip0 is None else np.linalg.norm(self.rel - self.slip0),
            )
        )

    def tick(self, seg, i):
        m, d = self.m, self.d
        if self.policy is not None and hasattr(seg, "command"):
            self.r = self.policy(d, seg.command[i], seg.q[i, self.body.iq[:26]], self.carrying)
        else:
            self.r = np.zeros(12)
        for j in range(10):
            q, v, a, l = seg.sample(i + j * 0.1)
            mj.mj_step1(m, d)
            self.body.torque(d, q, v, a, l, self.load, self.r)
            self.grip.drive()
            if self.observer is not None:
                self.observer(m, d)
            mj.mj_step2(m, d)
        self.q = seg.q[min(i + 1, seg.n - 1)].copy()
        mj.mj_forward(m, d)
        self.sample()
        self.runs += 1

    def run(self, seg, phase, update=None):
        self.phase = phase
        for i in range(seg.n - 1):
            if update is not None:
                update(i / (seg.n - 1))
            self.tick(seg, i)
            if self.monitor is not None:
                self.monitor()
            if self.d.qpos[2] < 0.50 or self.d.xmat[1, 8] < 0.60:
                raise RuntimeError("fall")

    def move(self, q, sec, phase, update=None):
        self.run(joint_path(self.q, q, sec), phase, update)

    def hold(self, sec, phase, update=None):
        self.move(self.q, sec, phase, update)

    def data(self):
        return {k: np.asarray([r[k] for r in self.log]) for k in self.log[0]}
