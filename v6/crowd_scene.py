"""Two independent, curved pedestrian tracks and a passive obstruction.

All poses/clock information here are simulation-only. R1 and the can are free
bodies. Only visitors are mocap; a driven spring rest length moves the chair.
"""

from dataclasses import dataclass
from unittest.mock import patch
from math import sin, pi
import mujoco as mj
import numpy as np
from field import scene as env
from v51 import rooms
from v52.test_traffic import START, actor
from v53 import wrist
from v54 import people_scene as ps
from scripts.check_media import require


@dataclass(frozen=True)
class Visitor(ps.Person):
    bow: float
    drift: float
    second_pause: float
    brisk: float


SEEDS = (8510, 8512, 8517, 8518, 8519)


def draw(index, nonce):
    rng = np.random.default_rng(np.random.SeedSequence([nonce, index]))
    f = rng.uniform
    a = int(rng.choice([-1, 1]))
    p = Visitor(
        f(1.307, 1.337),
        a,
        f(0.06, 1.15),
        f(0.349, 0.563),
        f(1.45, 2.88),
        f(0.336, 0.49),
        5,
        5,
        f(-0.026, 0.026),
        f(-0.018, 0.018),
        0.0,
        f(0.31, 0.55),
    )
    q = Visitor(
        f(1.895, 1.924),
        -a,
        f(2.27, 3.35),
        f(0.297, 0.412),
        f(0.88, 2.43),
        f(0.362, 0.594),
        5,
        5,
        f(-0.027, 0.027),
        f(-0.018, 0.018),
        f(0.22, 2.05) if rng.random() < 0.7 else 0.0,
        f(0.371, 0.618),
    )
    return ps.Corridor(
        SEEDS[index % len(SEEDS)],
        (p, q),
        f(2.465, 2.498),
        -f(0.984, 1.116),
        f(8.6, 10.74),
        f(20.55, 25.3),
    )


def progress(p, t):
    n = 0.215 * p.near_steps
    u = t - ps.clock(p) - p.pause
    if p.second_pause:
        # Stop on a planted step in the lane after a first attempt to clear it.
        v = ps.advance(u, p.depart, 0.215) + ps.advance(
            u - 0.215 / p.depart - 0.33 - p.second_pause,
            p.brisk,
            0.215 * (p.far_steps - 1),
        )
    else:
        v = ps.advance(u, p.depart, 0.215 * p.far_steps)
    return ps.advance(t - p.delay, p.approach, n) + v


def pose(p, t):
    distance = progress(p, t)
    theta = pi * distance / (0.215 * (p.near_steps + p.far_steps))
    dx = p.bow * sin(theta) ** 2 + p.drift * sin(2 * theta) ** 2
    for (x, y, z), quat in actor(p.origin, distance):
        yield (x + dx, y, z), quat


class Disturbance:
    def __init__(self, c, m, d):
        self.c, self.m, self.d = c, m, d
        self.seat = int(m.joint("chair_slide").qposadr[0])
        self.start = None

    def update(self, t):
        if self.start is None:
            return
        u = t - self.start
        c, d = self.c, self.d
        self.m.qpos_spring[self.seat] = (
            abs(c.chair_y) if c.entry <= u < c.withdraw else 0.0
        )
        for i, p in enumerate(c.people):
            xyz, qq = zip(*pose(p, u))
            d.mocap_pos[i * 9 : i * 9 + 9] = xyz
            d.mocap_quat[i * 9 : i * 9 + 9] = qq


def build(c, net, verbose=False):
    from .crowd import Delivery

    original = rooms.model

    def populated(seed, order, transform):
        def assemble(root):
            w = root.find("worldbody")
            w.remove(w.find("body[@name='courier']"))
            transform(root)
            ps.fixture(root, c)

        return original(seed, order, transform=assemble)

    with patch.object(rooms, "model", populated), patch.object(
        env, "initialize", lambda m, d, *_: mj.mj_forward(m, d)
    ):
        task = Delivery(c.seed, ["can"], net, START, verbose)
    require(task.m.nmocap == 18 and task.m.nu == 30 and not task.m.neq, "actor rig")
    wrist.install(task)
    return task
