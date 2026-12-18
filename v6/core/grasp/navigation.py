"""Online whole-body clearance from onboard depth and FK of the R1 model."""

import numpy as np
import mujoco as mj
from scipy.spatial import cKDTree
from controllers.locomotion import rot
from field.navigation import Routes as BaseRoutes, OnlineMap, norm, NORTH, angle
from tasks.state_machine import Fault


class Sweep:
    """Test robot collision volumes along proposed postures against the latest measured surfaces.

    All forward kinematics are evaluated on a private buffer. Only the robot's
    geometry is read. Furniture and cart poses are not available here.
    """

    def __init__(self, robot):
        self.r = robot
        m = self.m = robot.m
        self.probe = mj.MjData(m)
        ids = self.ids = np.flatnonzero(
            (m.body_rootid[m.geom_bodyid] == m.body("pelvis").id)
            & (m.geom_contype != 0)
        )
        self.b = m.geom_bodyid[ids]
        # A local bounding box is stored in the collision geometry's own frame.
        mat = np.empty((len(ids), 3, 3))
        for out, i in zip(mat, ids):
            mj.mju_quat2Mat(out.ravel(), m.geom_quat[i])
        self.offset = m.geom_pos[ids] + np.einsum(
            "kij,kj->ki", mat, m.geom_aabb[ids, :3]
        )
        self.matrix = mat
        self.half = m.geom_aabb[ids, 3:]
        self.radius = np.linalg.norm(self.half, axis=1)
        self.tree = None
        self.stats = dict(robot_geoms=len(ids), scans=0, tests=0, samples=0, rejected=0)
        self.hazards = []
        self.near = None

    def fk(self, q):
        d = self.probe
        d.qpos[:37] = q[:37]
        d.qpos[self.r.body.iq] = q[self.r.body.iq]
        mj.mj_kinematics(self.m, d)
        Q = d.xmat[self.b].reshape(-1, 3, 3)
        return d.xpos[self.b] + np.einsum("kij,kj->ki", Q, self.offset), Q @ self.matrix

    def observe(self, f, base):
        v, u = np.mgrid[: f.depth.shape[0] : 6, : f.depth.shape[1] : 6]
        p = f.world(v.ravel(), u.ravel())
        rel = p[:, :2] - base[:2]
        dist = np.linalg.norm(rel, axis=1)
        # The safety monitor keeps near planar returns which a navigation map
        # normally suppresses to avoid labelling the camera's own arm as furniture.
        layer = (
            (p[:, 2] > 0.60)
            & (p[:, 2] < 0.90)
            & (dist > 0.14)
            & (dist < 0.64)
            & (f.depth[v, u].ravel() > 0.10)
        )
        # Remove self returns by projecting measured robot geometry, including
        # the two forearms, into this local point cloud.
        if np.any(layer):
            ids = np.flatnonzero(layer)
            near = p[ids]
            tree = cKDTree(near)
            loc, axes = self.fk(self.r.q)
            for i, hits in enumerate(tree.query_ball_point(loc, self.radius + 0.033)):
                if hits:
                    hit = np.asarray(hits)
                    delta = (near[hit] - loc[i]) @ axes[i]
                    layer[
                        ids[hit[np.all(np.abs(delta) < self.half[i] + 0.021, axis=1)]]
                    ] = False
        self.near = None
        if not self.r.carrying and layer.sum() > 25:
            z = p[layer, 2]
            hist, edges = np.histogram(z, np.arange(0.6, 0.91, 0.006))
            k = int(hist.argmax())
            level = edges[k] + 0.003
            xy = p[layer][abs(z - level) < 0.008, :2]
            if len(xy) > 36 and np.max(np.ptp(xy, axis=0)) > 0.16:
                self.near = float(
                    np.percentile(np.linalg.norm(xy - base[:2], axis=1), 1)
                )
        keep = (
            (dist > 0.535)
            & (dist < 3.8)
            & (p[:, 2] > 0.06)
            & (p[:, 2] < 1.49)
            & (f.depth[v, u].ravel() > 0.12)
        )
        if self.near is not None:
            keep |= layer & (abs(p[:, 2] - level) < 0.008)
        self.cloud = p[keep]
        self.tree = cKDTree(self.cloud) if len(self.cloud) else None
        self.stats["scans"] += 1

    def check(self, centers, frames, why, pad=0.012):
        self.stats["tests"] += 1
        self.stats["samples"] += len(centers)
        if self.tree is None:
            return True
        # Broad phase by circumsphere, then oriented box with a tracking margin.
        dist, index = self.tree.query(
            centers, distance_upper_bound=float(self.radius.max() + pad)
        )
        t, j = np.nonzero(dist < self.radius + pad)
        if not len(j):
            return True
        delta = self.cloud[index[t, j]] - centers[t, j]
        inside = np.all(
            abs(np.einsum("ki,kij->kj", delta, frames[t, j])) <= self.half[j] + pad,
            axis=1,
        )
        if not np.any(inside):
            return True
        i = int(np.argmax(inside))
        self.stats["rejected"] += 1
        self.hazards.append(
            dict(
                t=round(self.r.d.time, 4),
                reason=why,
                sample=int(t[i]),
                body=self.m.body(self.b[j[i]]).name,
                point=self.cloud[index[t[i], j[i]]].tolist(),
            )
        )
        return False

    def waist(self):
        qs = []
        for yaw in np.linspace(-0.56, 0.56, 15):
            q = self.r.q.copy()
            q[20] = yaw
            q[35:37] = [0.05, 0.30 * yaw / 0.7]
            qs.append(self.fk(q))
        return self.check(
            np.array([o[0] for o in qs]), np.array([o[1] for o in qs]), "scan", 0.028
        )

    def transit(self, a, b):
        if self.tree is None:
            return True
        p, Q = self.fk(self.r.q)
        da = angle(b[2] - a[2])
        n = max(3, int(np.ceil(max(norm(b[:2] - a[:2]) / 0.055, abs(da) / 0.085))))
        t = np.linspace(0, 1, n + 1)
        T = np.repeat(np.eye(3)[None], n + 1, 0)
        T[:, :2, :2] = [rot(da * u) for u in t]
        pts = np.einsum("tij,kj->tki", T, p - np.r_[a[:2], 0])
        pts[:, :, :2] += a[:2] + t[:, None, None] * (b[:2] - a[:2])
        return self.check(pts, T[:, None] @ Q, "step", 0.015)


class Map(OnlineMap):
    # During a northbound crossing avoid committing to a pose far beyond
    # the left edge of the measured destination before the wall can be seen.
    line = None

    def clearance(self, points):
        result = super().clearance(points)
        if self.line is not None and np.ndim(points) == 1 and points[0] < self.line:
            return 0.0
        return result


class Routes(BaseRoutes):
    def __init__(self, r, start, vision, verbose=False):
        super().__init__(r, start, vision, verbose)
        self.grid = Map()
        self.sweep = Sweep(r)
        self.recovery = []
        self.replan_count = 0

    def observe(self, stage="local_map"):
        f, seen = super().observe(stage)
        if stage not in ("traffic", "crossing", "place_scan"):
            self.sweep.observe(f, self.vision.odom.stance)
        return f, seen

    def crossing(self, goal, heading=NORTH):
        if heading == NORTH:
            self.grid.line = goal[0] - 0.56
        try:
            return super().crossing(goal, heading)
        finally:
            self.grid.line = None

    def window(self, path, yaw, cross=False):
        item = super().window(path, yaw, cross)
        if item is not None and not self.sweep.transit(self.w.at, item[1]):
            return None
        return item

    def retreat(self, why, distance=0.235):
        a = self.w.at.copy()
        choices = []
        for lateral in [0.0, -0.10, 0.10, -0.21, 0.21]:
            p = a[:2] + rot(a[2]) @ [-distance, lateral]
            clearance = self.grid.clearance(np.linspace(a[:2], p, 10))
            b = np.r_[p, a[2]]
            if min(clearance) < min(0.27, clearance[0] - 0.025):
                continue
            if not self.sweep.transit(a, b):
                continue
            choices.append((0.2 * min(0.56, clearance[-1]) - abs(lateral), b))
        if not choices:
            raise Fault("retreat corridor obstructed")
        b = max(choices, key=lambda y: y[0])[1]
        self.recovery.append(
            dict(
                t=round(self.r.d.time, 4),
                action="retreat",
                reason=why,
                start=a.tolist(),
                end=b.tolist(),
            )
        )
        self.grid.record(self.r.d.time, [a[:2], b[:2]])
        self.walk(b)
        self.observe("after_retreat")

    def go(self, goal):
        for k in range(3):
            try:
                self.replan_count += 1
                return super().go(goal)
            except Fault as exc:
                if (
                    str(exc)
                    not in (
                        "no safe local velocity",
                        "no A* route",
                        "navigation stalled",
                    )
                    or k == 2
                ):
                    raise
                self.observe("blocked")
                if k == 0:
                    self.retreat(str(exc), 0.18)
                else:
                    # Change the viewing baseline on the more open side, then
                    # run A* again on the newly observed geometry.
                    a = self.w.at.copy()
                    options = []
                    for sign in [-1, 1]:
                        for length in [0.23, 0.35, 0.48]:
                            p = a[:2] + rot(a[2]) @ [-0.035, sign * length]
                            b = np.r_[p, a[2]]
                            clear = self.grid.clearance(np.linspace(a[:2], p, 14))
                            if clear.min() < min(
                                0.285, clear[0] - 0.01
                            ) or not self.sweep.transit(a, b):
                                continue
                            options.append(
                                (
                                    min(0.52, clear[-1])
                                    - 0.12 * norm(p - np.array(goal[:2])),
                                    b,
                                )
                            )
                    if not options:
                        raise Fault("no safe lateral bypass")
                    b = max(options, key=lambda y: y[0])[1]
                    self.recovery.append(
                        dict(
                            t=round(self.r.d.time, 4),
                            action="bypass",
                            reason=str(exc),
                            start=a.tolist(),
                            end=b.tolist(),
                        )
                    )
                    self.grid.record(self.r.d.time, [a[:2], b[:2]])
                    self.walk(b)
                    self.observe("bypass")
