"""Physical layout and per-object safety instrumentation for a continuous mission."""

import numpy as np
import mujoco as mj
from tasks.tabletop import StationRobot, Watch, NAMES
from simulation.tabletop import SPECS, build
from simulation.scene_builder import TASK
from controllers.arm_ik import Arm
from training.policy import Residual
from xml.etree import ElementTree as ET
from tasks.state_machine import Fault


def random_table(seed, first, duplicate=False):
    rng = np.random.default_rng(seed)
    keys = [first] + [k for k in NAMES if k != first] + (["can2"] if duplicate else [])
    points = {}
    for name in keys:
        for _ in range(1200):
            p = rng.uniform([0.358, -0.552], [0.962, 0.552])
            if all(np.linalg.norm(p - v[:2]) >= 0.201 for v in points.values()):
                break
        else:
            raise ValueError("No space left")
        points[name] = [*p, float(rng.uniform(-0.42, 0.42)) if name == "box" else 0.0]
    return points


def twin_model():
    from copy import deepcopy

    xml = build()
    world = xml.find("worldbody")
    can = deepcopy(world.find("body[@name='can']"))
    for node in can.iter():
        if "name" in node.attrib:
            name = node.attrib["name"]
            node.set("name", name.replace("can", "can2") if "can" in name else "second_" + name)
    world.append(can)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def reset(m, seed, points, first, start):
    rng = np.random.default_rng(seed + 14713)
    start[:] += rng.uniform(-0.015, 0.015, 3)
    mu = {}
    for group, geoms, limits in [
        ("floor", ["floor"], (0.88, 1.12)),
        ("table", ["table_A", "table_B"], (0.75, 0.90)),
        ("pad", [s + "_pad_" + i for s in ["left", "right"] for i in ["1", "2"]], (1.4, 1.64)),
    ]:
        mu[group] = float(rng.uniform(*limits))
        for g in geoms:
            m.geom(g).friction[0] = mu[group]
    q = Arm(m).stand(start)
    for name, (x, y, yaw) in points.items():
        a = m.joint(name + "_free").qposadr[0]
        q[a : a + 7] = [
            x,
            y,
            0.74005 + SPECS[name.rstrip("2")][1] / 2,
            np.cos(yaw / 2),
            0,
            0,
            np.sin(yaw / 2),
        ]
    r = Carrier(m, q, first, Residual(m))
    r.policy.reset()
    r.ids = list(points)
    r.items = [m.geom(k + "_collision").id for k in points]
    r.friction = mu
    r.delivered = {}
    r.elapsed = []
    r.cycle = 0
    r.hands = {}
    r.subject(first)
    return r


class Carrier(StationRobot):
    def subject(self, name):
        self.prop = name
        self.cq = int(self.m.joint(name + "_free").qposadr[0])
        self.can = self.grip.can = self.m.geom(name + "_collision").id
        for g in self.items:
            for j, table in enumerate(self.tables):
                self.allowed[g, table] = self.allowed[table, g] = (
                    j == 0 or g == self.can or g in self.delivered
                )
            for pads in self.grip.pad.values():
                for p in pads:
                    self.allowed[p, g] = self.allowed[g, p] = False
        self.sense()

    def audit(self, m, d):
        super().audit(m, d)
        if self.bad:
            a, b = d.contact.geom.T
            for i in np.flatnonzero(~self.allowed[a, b]):
                self.bad[0][2:] = [
                    m.geom(k).name or m.body(m.geom_bodyid[k]).name for k in [a[i], b[i]]
                ]
                break

    def tick(self, seg, i):
        super().tick(seg, i)
        self.elapsed.append((self.cycle, self.prop))
        for geom, (a, pos) in self.delivered.items():
            if np.linalg.norm(self.d.qpos[a : a + 3] - pos) > 0.03:
                raise Fault("previously placed object disturbed")


class Guard(Watch):
    limits = dict(
        Watch.limits,
        NAVIGATE_TO_TABLE_A=120.0,
        SCAN=20.0,
        REPOSITION=140.0,
        RETRY_GRASP=9.0,
        PRE_GRASP=10.0,
        CARRY_POSE=6.0,
        TURN_TO_TARGET=120.0,
        NAVIGATE_TO_TABLE_B=100.0,
        RETRACT_ARM=7.0,
        RETURN=110.0,
    )
