"""Local mapping and traffic estimates in the inertial/visual odometry frame."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from controllers.locomotion import rot
from autonomy.mapping import Grid, norm
from autonomy.navigation import Navigator, NORTH, motion
from tasks.state_machine import Fault
from whole_table.motion import angle
from .planes import surfaces


def usable(d):
    _, _, z, w, h = d["desk"]
    return (
        0.58 < z < 0.92
        and 0.40 < min(w, h)
        and max(w, h) < 1.56
        and 1.14 < max(w, h) / min(w, h) < 2.45
    )


def corner(d, dx, dy):
    return d["desk"][:2] + rot(d["yaw"]) @ np.array([dx, dy])


class OnlineMap(Grid):
    def __init__(self):
        super().__init__()
        self.votes = np.zeros_like(self.static, dtype=np.int16)

    def update(self, f, base, t):
        v, u = np.mgrid[: f.depth.shape[0] : 4, : f.depth.shape[1] : 4]
        xyz = f.world(v.ravel(), u.ravel())
        xy, z = xyz[:, :2], xyz[:, 2]
        bot = self.courier(f, xyz, v, u, t)
        dist = np.linalg.norm(xy - base, axis=1)
        valid = (
            (dist > 0.53)
            & (dist < 5.8)
            & (z > -0.035)
            & (z < 1.42)
            & (f.depth[::4, ::4].ravel() > 0.06)
        )
        obstacle = valid & (z > 0.067)
        if bot is not None:
            obstacle &= np.linalg.norm(xy - bot, axis=1) > 0.245
        points = self.ij(xy)
        free = np.zeros_like(self.static)
        floor = points[valid & (z < 0.035)]
        if len(floor):
            free[floor[:, 1], floor[:, 0]] = 1
            self.votes[free > 0] -= 2
            free = cv2.morphologyEx(free, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        ij = tuple(self.ij(base))
        cv2.circle(free, ij, 6, 1, -1)
        for x, y in floor[::28]:
            cv2.line(free, ij, (x, y), 1, 1)
        self.static[(free > 0) & (self.votes <= 0)] = 1
        q = points[obstacle]
        counts = np.bincount(q[:, 0] + 240 * q[:, 1], minlength=240**2).reshape(
            240, 240
        )
        self.votes += np.minimum(counts, 4).astype(np.int16)
        np.clip(self.votes, -1, 9, out=self.votes)
        self.static[self.votes >= 2] = 2
        if bot is not None:
            cv2.circle(self.static, tuple(self.ij(bot)), 5, 1, -1)
            cv2.circle(self.votes, tuple(self.ij(bot)), 5, 0, -1)
        fresh = [item for item in surfaces(f) if usable(item)]
        for item in fresh:
            d = item["desk"]
            old = next(
                (
                    o
                    for o in self.desks
                    if norm(np.subtract(d[:2], o["desk"][:2])) < 0.51
                ),
                None,
            )
            quality = (
                item["confidence"]
                + min(0.28, item["pixels"] / 40000.0)
                - 0.045 * norm(base - d[:2])
            )
            item["quality"] = quality
            if old is None:
                self.desks.append(item.copy())
            elif old["quality"] <= quality + 0.05:
                old.update(item)
            poly = [
                corner(item, 0.5 * dx * d[3], 0.5 * dy * d[4])
                for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            ]
            cv2.fillConvexPoly(self.static, self.ij(poly).astype("int32"), 2)
        self.distance = distance_transform_edt(self.static != 2) * self.resolution
        self.record(t)
        return fresh, bot

    def frontier(self, base, tried):
        """Score observable unknown space near a reachable free/unknown boundary."""
        unknown = (self.static == 0).astype("uint8")
        mask = (
            (cv2.dilate(unknown, np.ones((5, 5), np.uint8)) > 0)
            & (self.static == 1)
            & (self.distance > 0.46)
        )
        scores = cv2.boxFilter(unknown.astype(np.float32), -1, (33, 33))
        j, i = np.nonzero(mask)
        pts = self.xy(np.c_[i, j])
        if not len(pts):
            raise Fault("no reachable exploration front")
        distances = np.linalg.norm(pts - base, axis=1)
        gain = scores[j, i] - abs(distances - 1.2) * 0.36
        for old in tried:
            gain[np.linalg.norm(pts - old, axis=1) < 0.6] = -np.inf
        for k in np.argsort(-gain):
            if not np.isfinite(gain[k]):
                break
            if distances[k] < 0.55:
                continue
            delta = pts[k] - base
            heading = np.arctan2(delta[1], delta[0])
            if np.min(self.clearance(np.linspace(base, pts[k], 30))) > 0.30:
                return np.r_[pts[k], heading]
        raise Fault("exhausted frontier candidates")


class Traffic:
    """Fit reciprocating motion online without a known centre, amplitude or frequency."""

    def __init__(self):
        self.history = []
        self.last = None

    def fit(self, track, now):
        recent = np.array([p for p in track if now - p[0] < 9.5])
        if len(recent) < 5 or now - recent[0, 0] < 3.15 or now - recent[-1, 0] > 0.6:
            return None
        t = recent[:, 0] - now
        x = recent[:, 1]
        # Learn the dominant frequency by profile least squares. A short
        # observation can admit many fits. Account for the spread of rollouts.
        om = np.linspace(0.07, 0.41, 86)
        a = om[:, None] * t
        H = np.stack([np.ones_like(a), np.cos(a), np.sin(a)], axis=-1)
        coeff = np.linalg.pinv(H) @ x
        residual = (
            np.linalg.norm(np.einsum("kij,kj->ki", H, coeff) - x, axis=1)
            / len(t) ** 0.5
        )
        amp = np.linalg.norm(coeff[:, 1:], axis=1)
        valid = (amp > 0.21) & (amp < 3.2) & (amp * om < 0.48)
        if not valid.any():
            return None
        error = np.where(valid, residual, np.inf)
        best = int(np.argmin(error))
        keep = error <= error[best] + 0.00065
        if error[best] > 0.009:
            return None
        self.last = dict(
            t=float(now),
            omega=float(om[best]),
            velocity=float(om[best] * coeff[best, 2]),
            center=float(coeff[best, 0]),
            amplitude=float(amp[best]),
            samples=len(t),
            rmse=float(error[best]),
            hypotheses=int(sum(keep)),
        )
        self.history.append(self.last)
        return om[keep], coeff[keep], np.median(recent[:, 2])


class Routes(Navigator):
    def __init__(self, r, start, vision, verbose=False):
        super().__init__(r, start, vision, verbose)
        self.grid = OnlineMap()
        self.traffic = Traffic()

    def observe(self, stage="local_map"):
        r = self.r
        f = self.vision.observe(r.d, "head", stage)
        seen, bot = self.grid.update(f, self.vision.odom.stance[:2], r.d.time)
        self.vision.events[-1].update(
            desks=seen, cart=None if bot is None else bot.tolist()
        )
        self.log(
            stage,
            [(d["kind"], np.round(d["desk"], 2), round(d["yaw"], 3)) for d in seen],
            bot,
        )
        return f, seen

    def crossing(self, goal, heading=NORTH):
        r = self.r
        for i in range(52):
            self.observe("traffic")
            model = self.traffic.fit(self.grid.track, r.d.time)
            options = []
            if model is not None:
                freq, coef, y = model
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
                    pt = goal[:2] + [offset, 0]
                    pose = np.r_[pt, heading]
                    if self.grid.clearance(pt) < 0.34:
                        continue
                    a = self.w.at
                    delta = pt - a[:2]
                    if norm(delta) > 2.48:
                        continue
                    if min(self.grid.clearance(np.linspace(a[:2], pt, 45))) < 0.305:
                        continue
                    steps, vel = motion(a, pose)
                    tau = np.arange(0.0, 2.35 + 0.5 * steps, 0.09)
                    path = (
                        a[:2]
                        + np.clip((tau - 0.80) / (0.5 * steps), 0.0, 1.0)[:, None]
                        * delta
                    )
                    theta = tau * freq[:, None]
                    x = (
                        coef[:, 0, None]
                        + coef[:, 1, None] * np.cos(theta)
                        + coef[:, 2, None] * np.sin(theta)
                    )
                    clearance = float(np.hypot(path[:, 0] - x, path[:, 1] - y).min())
                    if clearance < 0.695:
                        continue
                    score = min(clearance, 1.05) - 0.65 * abs(offset) - 0.025 * steps
                    options.append((score, pose, vel, steps, clearance))
            if options:
                item = max(options, key=lambda x: x[0])
                check = r.monitor
                exposure = r.d.time + 1.4

                def monitor():
                    nonlocal exposure
                    check()
                    if r.d.time >= exposure:
                        self.observe("crossing")
                        exposure += 1.4

                r.monitor = monitor
                try:
                    self.commit(np.linspace(self.w.at[:2], item[1][:2], 30), item)
                finally:
                    r.monitor = check
                return
            self.grid.record(r.d.time, [])
            self.wait += 0.8
            r.hold(0.8, r.phase)
        raise Fault("no visually verified crossing")
