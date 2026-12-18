"""V4.1, single initialization, continuous motor-driven deliveries."""

from scripts.safety import inside
from tasks.tabletop_cli import write
from unittest.mock import patch
import numpy as np
import mujoco as mj
from controllers.locomotion import rot
from controllers.arm_ik import Arm
from field import mission as base
from .receiver import BothEdges
from field.rig import settings
from field.navigation import norm
from tasks.state_machine import Fault
from . import objects
from .objects import model, family, Eyes
from .navigation import Routes
from .localization import Odometry


def spawn(m, seed, xy):
    # Only admission of an initial state. Do not advance the clock, relocate objects
    # or change an episode in progress. Test the exact reset jitter before commit.
    start = xy.copy()
    jitter = np.random.default_rng(seed + 14713).uniform(-0.015, 0.015, 3)
    arm = Arm(m)
    root = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
    floor = m.geom("floor").id
    collisions = []
    for dist in [0.0, 0.14, 0.23, 0.32]:
        start[:2] = xy[:2] - dist * rot(xy[2])[:, 0]
        d = arm.d
        d.qpos[:] = arm.stand(start + jitter)
        bad = []
        init = d.qpos[:2].copy()
        for reach, side in [
            (0.0, 0.0),
            (0.04, 0.0),
            (0.0, -0.032),
            (0.0, 0.032),
            (-0.038, 0.0),
        ]:
            d.qpos[:2] = init + rot(start[2]) @ [reach, side]
            mj.mj_forward(m, d)
            for a, b in d.contact.geom:
                if root[a] == root[b] or floor in (a, b):
                    continue
                other = b if root[a] else a
                if m.geom_bodyid[other] == 0:
                    bad.append(dict(name=m.geom(other).name, envelope=[reach, side]))
        if not bad:
            return start, dict(
                original=xy.tolist(), backoff_m=dist, rejected_contacts=collisions
            )
        collisions.append(bad)
    raise Fault("invalid physical start")


class Mission(BothEdges):
    def __init__(self, seed, order, net, verbose=False, audit=False, archive=False):
        original = base.v3.reset

        def ready(m, seed, points, first, start):
            start[:], self.spawn = spawn(m, seed, start)
            return original(m, seed, points, first, start)

        with patch.multiple(
            base,
            objects=objects,
            family=family,
            Eyes=Eyes,
            Routes=Routes,
            Odometry=Odometry,
        ), patch.object(base.v3, "reset", ready):
            super().__init__(seed, order, net, verbose, audit, archive)
        self.s.limits.update(
            EXPLORE=165.0, SURVEY_B=82.0, ALIGN_TABLE_B=70.0, YIELD=110.0
        )

    def explore(self):
        n, r, s, w = self.nav, self.r, self.s, self.walker
        s.begin("EXPLORE")
        self.scan("explore")
        home = r.q.copy()
        down = home.copy()
        down[35:37] = [0.44, 0.0]
        r.move(down, 0.67, r.phase)
        self.scan("near_field")
        gap = n.sweep.near
        free = n.sweep.waist()
        if (
            not free
            or (gap is not None and gap < 0.43)
            or n.grid.clearance(w.at[:2]) < 0.38
        ):
            n.retreat("scan clearance", 0.235)
            self.scan("explore")
            if not n.sweep.waist():
                n.retreat("scan clearance", 0.13)
                if not n.sweep.waist():
                    raise Fault("insufficient space to rotate")
        home = r.q.copy()
        home[35:37] = [0.19, 0.0]
        for yaw in [0.80, -0.80, 0.0]:
            q = home.copy()
            q[20] = 0.7 * yaw
            q[35:37] = [0.05, 0.30 * yaw]
            r.move(q, 1.55 if yaw < 0 else 1.05, r.phase)
            r.hold(0.12, r.phase)
            self.scan("explore")
            if len(self.sources()) >= 2 and self.vision.label in self.vision.memory:
                break
        r.move(home, 1.04, r.phase)
        self.finish("depth and swept body scan")

    def run(self):
        with patch.object(base, "family", family):
            row = super().run()
        n = self.nav
        data = self.r.data()
        row.update(
            spawn=self.spawn,
            sweep=n.sweep.stats,
            hazards=n.sweep.hazards,
            recoveries=n.recovery,
            planning_calls=n.replan_count,
        )
        for leg in row["legs"]:
            i = leg["index"]
            cycles = np.array([0] + [c[0] for c in self.r.elapsed])
            carrying = data["carry"]
            length = min(len(cycles), len(carrying))
            mask = (cycles[:length] == i) & carrying[:length]
            if mask.any():
                stand = data["stand_xy"][:length][mask]
                leg.update(
                    stance_path_m=float(
                        np.linalg.norm(np.diff(stand, axis=0), axis=1).sum()
                    ),
                    max_tilt_deg=float(np.max(data["tilt"][:length][mask])),
                    max_slip_mm=float(np.max(data["slip"][:length][mask]) * 1000),
                )
        return row

    def save(self, row, name):
        r = self.r
        a = r.data()
        a["phase"][-1] = r.phase
        cycle, targets = zip(*([r.elapsed[0]] + r.elapsed))
        a.update(
            seed=self.seed,
            fps=50,
            target=targets,
            cycle=cycle,
            label=[self.order[k] for k in cycle],
            side=[
                r.hands.get(k, "") if t >= row["legs"][k].get("aligned_s", 1e8) else ""
                for k, t in zip(cycle, a["time"])
            ],
            odom=self.poses,
            **self.nav.grid.export()
        )
        stem = "v41_" + name
        np.savez_compressed(inside("outputs/traces/" + stem + ".npz"), **a)
        write("outputs/reports/" + stem + ".json", row)
