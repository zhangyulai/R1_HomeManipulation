"""Simulation-side corridor and event schedule. No controller imports this module."""

from dataclasses import dataclass
from unittest.mock import patch
from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from field import scene
from v51 import core, rooms
from v52.test_traffic import Fixture, START, actor, inject
from v53 import obstacle


@dataclass(frozen=True)
class Person:
    line: float
    direction: int
    delay: float
    approach: float
    pause: float
    depart: float
    near_steps: int
    far_steps: int

    @property
    def origin(self):
        return Fixture(0, self.direction, 1.0, 0.215 * self.near_steps, self.line, None)


@dataclass(frozen=True)
class Corridor:
    seed: int
    people: tuple
    chair_x: float
    chair_y: float
    entry: float
    withdraw: float


def configuration(index, key):
    rng = np.random.default_rng(key + index * 3079)
    a = int(rng.choice([-1, 1]))
    pick = rng.uniform
    first = Person(
        pick(1.31, 1.334),
        a,
        pick(0.05, 0.76),
        pick(0.416, 0.562),
        pick(1.68, 2.24),
        pick(0.327, 0.423),
        5,
        5,
    )
    second = Person(
        pick(1.900, 1.916),
        -a,
        pick(2.42, 3.18),
        pick(0.297, 0.419),
        pick(0.58, 1.17),
        pick(0.495, 0.68),
        5,
        5,
    )
    return Corridor(
        8510 + index % 10,
        (first, second),
        pick(2.46, 2.50),
        int(rng.choice([-1, 1])) * pick(0.98, 1.112),
        pick(8.75, 10.22),
        pick(17.7, 20.95),
    )


def advance(t, speed, distance):
    """Trapezoidal velocity profile with finite accelerations at start and stop."""
    ramp = 0.33
    end = distance / speed + ramp
    if t <= 0:
        return 0.0
    if t >= end:
        return distance
    if t < ramp:
        return speed * t * t / (2 * ramp)
    if end - t < ramp:
        return distance - speed * (end - t) ** 2 / (2 * ramp)
    return speed * (t - ramp / 2)


def clock(p):
    return p.delay + 0.215 * p.near_steps / p.approach + 0.33


def step(p, t):
    # Constant 215-mm distance per step. A pause begins in double support.
    a = p.near_steps * 0.215
    b = p.far_steps * 0.215
    distance = advance(t - p.delay, p.approach, a) + advance(
        t - clock(p) - p.pause, p.depart, b
    )
    return distance


def pose(person, t):
    return actor(person.origin, step(person, t))


def fixture(root, c):
    w = root.find("worldbody")
    # Prefix every limb and geometry so simultaneous contact cannot alias the actors.
    for name, p, color in zip(
        ("violet", "jade"), c.people, (".69 .027 .65 1", ".019 .70 .50 1"), strict=True
    ):
        template = ET.fromstring("<mujoco><worldbody/></mujoco>")
        inject(template, p.origin)
        for body, (pos, quat) in zip(
            template.find("worldbody"), pose(p, 0), strict=True
        ):
            body.set("name", name + "_" + body.get("name"))
            body.set("pos", scene.fmt(pos))
            body.set("quat", scene.fmt(quat))
            for g in body.findall("geom"):
                label = g.get("name")
                g.set("name", name + "_" + label)
                if label == "visitor_shirt":
                    g.set("type", "capsule")
                    g.set("size", ".151 .171")
                    g.set("pos", "0 0 .246")
                    g.set("rgba", color)
                elif "sleeve" in label:
                    g.set("rgba", ".111 .15 .20 1")
            w.append(body)
    # Full dynamic passive office chair. A spring setpoint is changed twice;
    # its position, velocity and contact forces are integrated entirely by MuJoCo.
    obstacle.add(root, c.seed, np.zeros(3), [c.chair_x, c.chair_y])
    joint = w.find("body[@name='aisle_chair']/joint")
    joint.set("axis", "0 -1 0" if c.chair_y > 0 else "0 1 0")


def build(c):
    original = rooms.model

    def populate(seed, order, transform):
        def assemble(root):
            w = root.find("worldbody")
            w.remove(w.find("body[@name='courier']"))
            transform(root)
            fixture(root, c)

        return original(seed, order, transform=assemble)

    with patch.object(rooms, "model", populate), patch.object(
        scene, "initialize", lambda m, d, *_: mj.mj_forward(m, d)
    ):
        task = core.Base(c.seed, ["can"], None, START)
    if task.m.nmocap != 18 or task.m.nu != 30 or task.m.neq:
        raise ValueError("unexpected actor or robot constraints")
    return task


class Animate:
    """Replayable purely exogenous disturbances. No robot or sensor inputs."""

    def __init__(self, c, m, d):
        self.chair = int(m.joint("chair_slide").qposadr[0])
        self.c = c
        self.origins = [p.origin for p in c.people]
        self.m, self.d = m, d

    def update(self, t):
        c, d = self.c, self.d
        self.m.qpos_spring[self.chair] = (
            abs(c.chair_y) if c.entry <= t < c.withdraw else 0.0
        )
        for i, p in enumerate(c.people):
            poses, quats = zip(*actor(self.origins[i], step(p, t)))
            d.mocap_pos[i * 9 : i * 9 + 9] = poses
            d.mocap_quat[i * 9 : i * 9 + 9] = quats
