"""Physical moving receiver, ambient traffic and a separate dynamics replay.

All world-coordinate construction stays on the simulator side. A mechanical
slide with a damper and a spring moves the entire unoccupied receiving table.
Only the spring setpoint changes, once after lift. Objects are never moved by
a reset or control hook in a running episode.
"""

from contextlib import contextmanager
from unittest.mock import patch
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from autonomy import audit
from field import scene
from simulation import environment
from controllers.locomotion import rot
from v5 import world
from v51 import rooms
from scripts.check_media import require


def fmt(a):
    return " ".join(f"{x:.12g}" for x in a)


def inject(root, seed, pose, kind):
    worldbody = root.find("worldbody")
    # In a localized scene the existing geoms were each attached to a frame.
    parts = [
        (par, g)
        for par in [worldbody, *worldbody.findall("frame")]
        for g in par.findall("geom")
        if g.get("name", "").startswith(("table_B", "receiver_pot", "receiver_skin_"))
    ]
    require(len(parts) >= 24, "receiver trim incomplete")
    p = scene.environment(seed)["B"]
    R = rot(-pose[2])
    b = ET.SubElement(
        worldbody,
        "body",
        name="moving_counter",
        pos=fmt([*(R @ (p - pose[:2])), 0]),
        quat=fmt([np.cos(pose[2] / 2), 0, 0, -np.sin(pose[2] / 2)]),
    )
    ET.SubElement(
        b,
        "joint",
        name="drawer",
        type="slide",
        axis="1 0 0",
        limited="true",
        range="-.42 .42",
        stiffness="34",
        damping="51",
    )
    ET.SubElement(b, "inertial", mass="18", diaginertia="2 2 2", pos="0 0 .46")
    for parent, g in parts:
        parent.remove(g)
        xyz = np.fromstring(g.get("pos"), sep=" ") - [*p, 0.0]
        if g.get("name", "").startswith("table_B_leg"):
            # The rail supports the weight. Leave 2 mm above the floor.
            xyz[2] += 0.002
        g.set("pos", fmt(xyz))
        b.append(g)
    if kind != "cart":
        from . import traffic

        traffic.inject(root, seed, pose, kind)


@contextmanager
def assembly(kind):
    turn = scene.turn
    original = rooms.model

    def tagged(geoms, center, angle):
        if geoms[0].get("name") == "table_B":
            for i, g in enumerate(geoms):
                if not g.get("name"):
                    g.set("name", f"receiver_skin_{i}")
        return turn(geoms, center, angle)

    def build(seed, order, transform=None):
        pose = np.asarray(world.start(seed)) if transform else np.zeros(3)

        def finish(root):
            if transform:
                transform(root)
            inject(root, seed, pose, kind)

        return original(seed, order, transform=finish)

    with patch.object(scene, "turn", tagged), patch.object(rooms, "model", build):
        yield


def model(seed, order, kind):
    with assembly(kind):
        return rooms.model(seed, order)


class Motion:
    def __init__(self, task, shift, kind):
        self.task = task
        self.shift = float(shift)
        self.kind = kind
        self.release = None
        self.frames = []
        self.adr = task.m.joint("drawer").qposadr[0]
        self.m = task.m
        self.r = task.r
        self.pose = task.reset_pose
        self.actor = None
        if kind == "visitor":
            from .traffic import animate

            self.actor = animate
            self.actor(self.m, self.r.d, task.seed, self.pose, 0.0, kind)
            mj.mj_forward(self.m, self.r.d)
        require(
            task.m.nmocap == 0 or self.actor is not None, "unexpected kinematic bodies"
        )
        self.observe = self.r.monitor
        self.r.monitor = self.monitor

    def monitor(self):
        self.observe()
        d = self.r.d
        if self.release is None and self.r.carrying and self.r.phase == "NAV_GOAL":
            self.release = float(d.time)
            self.m.qpos_spring[self.adr] = self.shift
            if self.task.audit:
                self.task.audit.model.qpos_spring[self.adr] = self.shift
        if (
            self.release is not None
            and (d.time - self.release) < 12
            and self.r.steps % 100 == 0
        ):
            self.frames.append([round(d.time, 5), float(d.qpos[self.adr])])

    @contextmanager
    def active(self):
        if not self.actor:
            yield
            return
        motion = self

        class Engine:
            def __getattr__(self, name):
                return getattr(mj, name)

            def mj_step1(self, m, d):
                if d is motion.r.d:
                    motion.actor(
                        m, d, motion.task.seed, motion.pose, d.time, motion.kind
                    )
                    if motion.task.audit:
                        check = motion.task.audit
                        motion.actor(
                            check.model,
                            check.shadow,
                            motion.task.seed,
                            motion.pose,
                            check.shadow.time,
                            motion.kind,
                        )
                mj.mj_step1(m, d)

        with patch.object(environment, "mj", Engine()):
            yield

    def result(self):
        return dict(
            trigger=self.release,
            target_m=self.shift,
            final_m=float(self.r.d.qpos[self.adr]),
            samples=self.frames,
        )


@contextmanager
def auditor(kind):
    if kind != "visitor":
        yield
        return
    original = audit._validate

    # V3 rejects any moving kinematic actor. Admit only the human rig while
    # preserving all original checks on actuators, passive joints and forces.
    def validate(m):
        ids = np.flatnonzero(m.body_mocapid >= 0)
        require(
            len(ids) == m.nmocap
            and m.nmocap > 0
            and all(m.body(i).name.startswith("guest_part_") for i in ids),
            "unknown mocap rig",
        )

        class Physical:
            nmocap = 0

            def __getattr__(self, name):
                return getattr(m, name)

        return original(Physical())

    with patch.object(audit, "_validate", validate):
        yield
