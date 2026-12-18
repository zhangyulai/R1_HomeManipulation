"""Local-frame RGB-D mapping. No global axes, apartment poses or corridor limits."""

from unittest.mock import patch
import numpy as np
from controllers.locomotion import rot
from field import navigation as nav, planes
from v41.navigation import Routes as Older
from v41.recovery import Wider
from tasks.state_machine import Fault
from autonomy.navigation import motion
from .memory import Memory


def unit(a):
    return np.array([np.cos(a), np.sin(a)])


def bearing(p):
    return float(np.arctan2(p[1], p[0]))


def norm(p):
    return float(np.linalg.norm(p))


def across(v):
    return np.array([-v[1], v[0]])


class Grid(nav.OnlineMap):
    origin = np.array([-8.4, -8.4])
    resolution = 0.070

    def classify(self, frame):
        # A canonical rectangle fit has a 90 degree ambiguity. Resolve it
        # using metric size and the accessible long face near observed free space.
        out = []
        for d in planes.surfaces(frame):
            x, y, z, w, h = d["desk"]
            short, long = sorted((w, h))
            if not (0.69 < z < 0.79 and 0.403 < short < 0.84 and 0.81 < long < 1.33):
                continue
            kitchen = long > 1.103 or (short > 0.66 and long > 1.04)
            if not kitchen and short > 0.665:
                continue
            axis = d["yaw"] + (np.pi / 2 if w > h else 0.0)
            normal = unit(axis)
            # Nearest navigable long face; preserve approach side on revisits.
            prev = next(
                (
                    q
                    for q in self.desks
                    if norm(np.array(q["desk"][:2]) - [x, y]) < 0.45
                    and (q["kind"] == "source") == kitchen
                ),
                None,
            )
            toward = np.array([x, y]) - frame.origin[:2]
            if prev is not None:
                toward = unit(prev["yaw"] + (0 if kitchen else np.pi / 2))
            if normal @ toward < 0:
                axis += np.pi
            a = axis - (0 if kitchen else np.pi / 2)
            out.append(
                dict(
                    d,
                    kind="source" if kitchen else "goal",
                    desk=[x, y, z, *([short, long] if kitchen else [long, short])],
                    yaw=bearing(unit(a)),
                )
            )
        return out

    def update(self, f, base, t):
        with patch.object(nav, "surfaces", self.classify):
            return super().update(f, base, t)


class Routes(Wider):
    def __init__(self, r, start, vision, verbose=False):
        super().__init__(r, start, vision, verbose)
        self.grid = Grid()
        self.memory = Memory()
        vision.book = self.memory
        self.anchor = None
        self.crossings = []
        self.collect = False

    def observe(self, stage="local_map"):
        f, seen = super().observe(stage)
        self.memory.update(
            f,
            seen,
            self.r.d.time,
            self.collect and stage not in ("traffic", "crossing"),
        )
        return f, seen

    def target(self, kind):
        return [d for d in self.grid.desks if d["kind"] == kind]

    def corridor(self):
        """Estimate the travel tangent from visible counter edges and landmarks."""
        desks = self.target("source")
        goals = self.target("goal")
        if not desks:
            raise Fault("no visual kitchen reference")
        if not goals and not self.grid.track:
            return None
        xy = np.array([d["desk"][:2] for d in desks])
        ahead = (
            np.array(goals[-1]["desk"][:2])
            if goals
            else np.median(np.asarray(self.grid.track)[:, 1:], axis=0)
        )
        # Infer the sign from the observed destination or the traffic cluster.
        axes = [unit(2 * d["yaw"]) for d in desks]
        long = across(unit(0.5 * bearing(np.sum(axes, axis=0))))
        if long @ (ahead - xy.mean(0)) < 0:
            long = -long
        return long

    def fit(self, now, forward):
        samples = np.asarray([v for v in self.grid.track if now - v[0] < 9.5])
        if len(samples) < 5:
            return None
        xy = samples[:, 1:]
        right = -across(forward)
        _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
        if np.ptp(xy @ vt[0]) > 0.044 and abs(right @ vt[0]) > 0.85:
            right = vt[0] * np.sign(right @ vt[0])
        fwd = across(right)
        local = np.c_[samples[:, 0], xy @ right, xy @ fwd]
        fit = self.traffic.fit(local, now)
        if fit is None:
            return None
        self.traffic.history[-1].update(
            tangent=right.tolist(), transverse_m=float(fit[2])
        )
        return (*fit, right, fwd)

    def crossing(self, goal, heading=None):
        """Evaluate gait and moving cart in their measured, potentially oblique basis."""
        r = self.r
        forward = unit(heading)
        for _ in range(58):
            self.observe("traffic")
            model = self.fit(r.d.time, forward)
            options = []
            if model is not None:
                freq, coef, y, lateral, transverse = model
                for offset in [
                    0.0,
                    0.16,
                    -0.16,
                    0.32,
                    -0.32,
                    0.48,
                    -0.48,
                    0.64,
                    -0.64,
                    0.8,
                    -0.8,
                    0.96,
                    -0.96,
                ]:
                    pt = goal[:2] + offset * lateral
                    pose = np.r_[pt, heading]
                    a = self.w.at
                    delta = pt - a[:2]
                    if norm(delta) > 2.52 or self.grid.clearance(pt) < 0.34:
                        continue
                    if np.min(self.grid.clearance(np.linspace(a[:2], pt, 45))) < 0.305:
                        continue
                    steps, vel = motion(a, pose)
                    tau = np.arange(0.0, 2.35 + 0.50 * steps, 0.09)
                    path = (
                        a[:2]
                        + np.clip((tau - 0.8) / (0.50 * steps), 0, 1)[:, None] * delta
                    )
                    theta = tau * freq[:, None]
                    x = (
                        coef[:, 0, None]
                        + coef[:, 1, None] * np.cos(theta)
                        + coef[:, 2, None] * np.sin(theta)
                    )
                    clear = float(
                        np.hypot(path @ lateral - x, path @ transverse - y).min()
                    )
                    if clear < 0.695:
                        continue
                    score = min(clear, 1.05) - 0.80 * abs(offset) - 0.025 * steps
                    options.append((score, pose, vel, steps, clear))
            if options:
                item = max(options, key=lambda s: s[0])
                check = r.monitor
                trigger = r.d.time + 1.4

                def monitor():
                    nonlocal trigger
                    check()
                    if r.d.time >= trigger:
                        self.observe("crossing")
                        trigger += 1.4

                self.crossings.append(
                    dict(
                        t=float(r.d.time),
                        direction=forward.tolist(),
                        clearance_m=item[4],
                        tangent=lateral.tolist(),
                    )
                )
                r.monitor = monitor
                try:
                    self.commit(np.linspace(self.w.at[:2], item[1][:2], 30), item)
                finally:
                    r.monitor = check
                return
            self.grid.record(r.d.time, [])
            self.wait += 0.8
            r.hold(0.8, r.phase)
        raise Fault("no measured safe crossing")
