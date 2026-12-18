"""V2 household transport with a free base, five free objects and selected-arm payload."""

import json
import re
import numpy as np
import mujoco as mj
from controllers.arm_ik import Arm
from controllers.locomotion import Walk
from training.policy import Residual
from simulation.environment import Robot
from simulation.scene_builder import TASK
from simulation.tabletop import SPECS
from tasks.can_transport import Transport
from tasks.state_machine import Monitor, LIMITS
from navigation.planner import Grid
from vision.tabletop import Tracker
from vision.detector import NotFound
from scripts.safety import inside

NAMES = tuple(SPECS)


def layout(seed, name, half=None):
    """Sample two front-row positions and three deeper positions without overlap.
    Half selects a benchmark stratum, never an arm command.
    """
    rng = np.random.default_rng(seed)
    sign = (1 if rng.integers(2) else -1) if half is None else half
    points = {}
    order = [k for k in NAMES if k != name]
    rng.shuffle(order)
    for k, s in [(name, sign), (order[0], -sign)]:
        x = rng.uniform(0.378, 0.428) if k != "apple" else rng.uniform(0.375, 0.403)
        y = rng.uniform(0.145, 0.267) if k != "box" else rng.uniform(0.182, 0.247)
        points[k] = [x, s * y]
    for k in order[1:]:
        for _ in range(150):
            xy = rng.uniform([0.58, -0.47], [0.912, 0.47])
            if min(np.linalg.norm(xy - p) for p in points.values()) > 0.17:
                points[k] = xy.tolist()
                break
        else:
            raise ValueError("no free tabletop location")
    return points


class StationRobot(Robot):
    def __init__(self, m, q, target, policy):
        self.items = [m.geom(k + "_collision").id for k in NAMES]
        self.passive = set(self.items) - {m.geom(target + "_collision").id}
        self.table_a = m.geom("table_A").id
        super().__init__(m, q, policy=policy, target=target)
        self.grip.grasp_limits = (0.053, 0.079)
        self.steps = 0
        self.allowed = np.zeros((m.ngeom, m.ngeom), dtype=bool)
        for a, b in (
            [(self.floor, g) for g in self.foot]
            + [(g, self.tables[0]) for g in self.items]
            + [(self.can, self.tables[1])]
        ):
            self.allowed[a, b] = self.allowed[b, a] = True
        self.observer = self.audit

    def select(self, arm):
        self.side = arm.side
        self.arm = arm
        self.hand = self.body.h = arm.site
        for side, pads in self.grip.pad.items():
            for g in pads:
                self.allowed[self.can, g] = self.allowed[g, self.can] = side == self.side
        if self.policy is not None:
            s = self.policy.sense
            s.tcp = self.hand
            s.pads = self.grip.pad[self.side]
            s.can = self.m.body(self.prop).id
            s.can_geom = self.can

    @property
    def tilt(self):
        return np.degrees(np.arccos(np.clip(self.d.body(self.prop).xmat[8], -1.0, 1.0)))

    def audit(self, m, d):
        self.steps += 1
        if d.ncon:
            a, b = d.contact.geom.T
            bad = ~self.allowed[a, b]
            if np.any(bad) and not self.bad:
                k = np.argmax(bad)
                self.bad.append(
                    [round(d.time, 4), self.phase, m.geom(a[k]).name, m.geom(b[k]).name]
                )
        if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
            raise RuntimeError("Unexpected applied force")

    def sense(self):
        self.contact = [False, False]
        self.support = [False, False]
        for c in self.d.contact:
            a, b = int(c.geom1), int(c.geom2)
            if self.can in (a, b):
                other = b if a == self.can else a
                if other in self.tables:
                    self.contact[self.tables.index(other)] = True
            if self.floor in (a, b):
                other = b if a == self.floor else a
                if other in self.foot:
                    self.support[self.foot.index(other)] = True


class Watch(Monitor):
    limits = dict(
        LIMITS, PRE_GRASP=6.0, APPROACH_CAN=6.0, RETRY_GRASP=7.0, VERIFY_GRASP=2.0, RETRACT_ARM=6.0
    )
    floor_limit = 0.750

    def check(self):
        r = self.r
        if (
            r.phase == "LIFT_CAN"
            and r.carrying
            and r.contact[0]
            and not r.bad
            and r.tilt < 8
            and self.loss >= 1
            and min(r.log[-1]["force"]) <= 1.2
        ):
            # The object has slipped, but the A worktop still supports it.
            # Losses in the corridor are terminal faults, never resets.
            raise NotFound("Lost finger support during lift on table A")
        super().check()


class Trial(Transport):
    def __init__(
        self, m, seed, name, detector, half=None, stage="demo", archive=False, observer=None
    ):
        from manipulation.tabletop import SelectAndCarry

        self.m, self.seed, self.name, self.stage = m, seed, name, stage
        self.start, self.a, self.turn, self.b = [
            np.array(TASK[k]) for k in ("start", "pick", "turn", "place")
        ]
        self.grid = Grid(m)
        for a, b in ((self.start, self.a), (self.a, self.turn), (self.turn, self.b)):
            self.grid.segment(a, b)
        rng = np.random.default_rng(seed + 7927)
        self.start[:2] += rng.uniform(-0.018, 0.018, 2)
        self.start[2] += rng.uniform(-0.018, 0.018)
        self.friction = {}
        for key, geoms, limits in [
            ("floor", ["floor"], (0.88, 1.12)),
            ("table", ["table_A", "table_B"], (0.75, 0.9)),
            ("pad", [s + "_pad_" + k for s in ("left", "right") for k in ("1", "2")], (1.4, 1.64)),
        ]:
            mu = float(rng.uniform(*limits))
            for g in geoms:
                m.geom(g).friction[0] = mu
            self.friction[key] = mu
        self.w0 = Walk(m, self.start, self.a, swing=True)
        arm = Arm(m)
        q = arm.stand(self.a, x=-0.066) if stage == "grasp" else self.w0.q[0].copy()
        q[arm.iq[26:]] = 0.019
        self.points = layout(seed, name, half)
        for k, xy in self.points.items():
            iq = m.joint(k + "_free").qposadr[0]
            q[iq : iq + 3] = [*xy, TASK["table_A"][2] + SPECS[k][1] / 2 + 0.00005]
        a = m.joint(name + "_free").qposadr[0]
        self.can_start = q[a : a + 3].copy()
        self.r = StationRobot(m, q, name, Residual(m))
        self.r.policy.reset()
        if observer is not None:
            audit = self.r.observer

            def observe(m, d):
                audit(m, d)
                observer(m, d)

            self.r.observer = observe
        self.s = Watch(self.r)
        self.vision = Tracker(m, name, detector, archive)
        self.arm = SelectAndCarry(self.r, self.s, self.vision)
        self.placements = {}

    def metrics(self):
        row = super().metrics()
        row["initial_target"] = row.pop("initial_can")
        row.update(
            target=self.name,
            layout=self.points,
            side=self.arm.choice,
            destination=self.arm.destination.tolist(),
            friction=self.friction,
            recovery=self.arm.retries,
            arm_candidates=self.arm.candidates,
            control_updates=self.arm.updates,
            physics_steps=self.r.steps,
            warnings=int(self.r.d.warning.number.sum()),
        )
        row["success"] = bool(
            row["success"] and row["carry"] and not row["warnings"] and not self.r.bad
        )
        return row

    def save_v2(self, row, name):
        if not re.fullmatch("[a-z0-9_]+", name):
            raise ValueError("bad output name")
        base = "v2_" + name
        trace = {k: v[:-1] for k, v in self.r.data().items()}
        trace["phase"][-1] = self.r.phase
        np.savez_compressed(
            inside("outputs/traces/" + base + ".npz"), **trace, fps=50, seed=self.seed
        )
        if self.vision.images:
            obs = {
                k: np.stack([getattr(f, k) for f in self.vision.images])
                for k in ("rgb", "depth", "origin", "K", "rotation")
            }
            np.savez_compressed(inside("outputs/traces/" + base + "_rgbd.npz"), **obs)
        inside("outputs/reports/" + base + ".json").write_text(
            json.dumps(dict(metrics=row, events=self.s.events), indent=2, allow_nan=False)
        )
