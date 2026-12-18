"""Incremental RGB-D occupancy grid in the odometry frame. No simulator access."""

from heapq import heappush, heappop
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from tasks.state_machine import Fault
from .surfaces import surfaces


def norm(v):
    return float(np.linalg.norm(v))


class Grid:
    origin = np.array([-5.8, -4.1])
    resolution = 0.05

    def __init__(self):
        self.static = np.zeros((240, 240), np.uint8)
        self.track = []
        self.desks = []
        self.snapshots = []
        self.last_route = []
        self.distance = None

    def ij(self, p):
        return np.clip(
            np.floor((np.asarray(p) - self.origin) / self.resolution).astype(int),
            0,
            239,
        )

    def xy(self, ij):
        return self.origin + (np.asarray(ij) + 0.5) * self.resolution

    def record(self, t, path=None):
        if path is not None:
            self.last_route = np.asarray(path).copy()
        pixels = self.static.copy()
        if self.track and t - self.track[-1][0] < 2.0:
            cv2.circle(pixels, tuple(self.ij(self.track[-1][1:])), 4, 3, -1)
        self.snapshots.append((t, pixels, self.last_route))

    def export(self):
        t, g, p = zip(*self.snapshots)
        paths = np.full((len(t), max(2, max(map(len, p))), 2), np.nan)
        for a, b in zip(paths, p):
            if len(b):
                a[: len(b)] = b
        return dict(
            grid_time=np.array(t),
            grid=np.stack(g),
            paths=paths,
            origin=self.origin,
            resolution=self.resolution,
        )

    def courier(self, frame, cloud, v, u, t):
        # Fit the teal housing, radius 178 mm. The white top and foot ring are excluded.
        hsv = cv2.cvtColor(frame.rgb[::4, ::4], cv2.COLOR_RGB2HSV).reshape(-1, 3)
        mask = (
            (hsv[:, 0] >= 81)
            & (hsv[:, 0] <= 99)
            & (hsv[:, 1] > 145)
            & (cloud[:, 2] > 0.116)
            & (cloud[:, 2] < 0.400)
        )
        pts = cloud[mask, :2]
        if len(pts) < 10:
            return None
        med = np.median(pts, axis=0)
        pts = pts[np.linalg.norm(pts - med, axis=1) < 0.29]
        if len(pts) < 10:
            return None
        ray = med - frame.origin[:2]
        c = med + 0.145 * ray / max(0.1, norm(ray))
        for _ in range(7):
            vec = c - pts
            rad = np.maximum(0.0001, np.linalg.norm(vec, axis=1))
            c -= np.linalg.lstsq(vec / rad[:, None], rad - 0.178, rcond=None)[0]
        if np.median(abs(rad - 0.178)) > 0.004 or np.ptp(pts, axis=0).max() < 0.049:
            return None
        self.track.append((float(t), *c))
        return c

    def update(self, frame, base, t):
        v, u = np.mgrid[0 : frame.depth.shape[0] : 4, 0 : frame.depth.shape[1] : 4]
        xyz = frame.world(v.ravel(), u.ravel())
        xy, z = xyz[:, :2], xyz[:, 2]
        bot = self.courier(frame, xyz, v, u, t)
        dist = np.linalg.norm(xy - base, axis=1)
        valid = (dist > 0.52) & (dist < 5.8) & (z > -0.04) & (z < 1.45)
        obs = (z > 0.067) & valid
        if bot is not None:
            obs &= np.linalg.norm(xy - bot, axis=1) > 0.25
        if self.track:
            # Low returns in the tracked band that are consistent with a
            # previous observation of this cart must not become permanent walls.
            for _, x, y in self.track[-4:]:
                obs &= ~(
                    (z < 0.55)
                    & (abs(xy[:, 1] - y) < 0.205)
                    & (abs(xy[:, 0] - x) < 0.24)
                )
        indices = self.ij(xy)
        free = np.zeros_like(self.static)
        floor = indices[valid & (z < 0.035)]
        if len(floor):
            free[floor[:, 1], floor[:, 0]] = 1
            free = cv2.morphologyEx(free, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        start = tuple(self.ij(base))
        cv2.circle(free, start, 6, 1, -1)
        # Project depth rays through visible floor to fill holes between pixels.
        for x, y in floor[::29]:
            cv2.line(free, start, (x, y), 1, 1)
        self.static[(free > 0) & (self.static == 0)] = 1
        cells = indices[obs]
        self.static[cells[:, 1], cells[:, 0]] = 2
        if bot is not None:
            cv2.circle(self.static, tuple(self.ij(bot)), 5, 1, -1)
        found = surfaces(frame)
        for item in found:
            c = np.array(item["desk"][:2])
            same = next(
                (
                    d
                    for d in self.desks
                    if d["kind"] == item["kind"] and norm(c - d["desk"][:2]) < 0.57
                ),
                None,
            )
            if same is None:
                self.desks.append(item.copy())
            else:
                same.update(item)
            half = np.asarray(item["desk"][3:]) / 2
            cv2.rectangle(
                self.static, tuple(self.ij(c - half)), tuple(self.ij(c + half)), 2, -1
            )
        self.distance = distance_transform_edt(self.static != 2) * self.resolution
        self.record(t)
        return found, bot

    def clearance(self, points):
        ij = self.ij(points)
        return self.distance[ij[..., 1], ij[..., 0]]

    def route(self, start, end, margin=0.35):
        a, b = tuple(self.ij(start)), tuple(self.ij(end))
        costs = (
            1.0 + 0.56 * (self.static == 0) + np.maximum(0.50 - self.distance, 0.0) * 4
        )
        costs[self.distance < margin] = np.inf
        # A gait may begin close to furniture. Require increasing clearance
        # until the normal safety envelope is recovered.
        for pt in (a, b):
            x, y = pt
            if not np.isfinite(costs[y, x]):
                for j in range(max(y - 9, 0), min(y + 10, 240)):
                    for i in range(max(x - 9, 0), min(x + 10, 240)):
                        if self.distance[j, i] >= self.distance[y, x] - 0.01:
                            costs[j, i] = 1 + 4 * max(0.50 - self.distance[j, i], 0.0)
        if norm(np.subtract(start, end)) < 0.04:
            return np.array([start, end])
        heap = [(0.0, 0.0, a)]
        parent = {a: None}
        g = {a: 0.0}
        moves = [
            (x, y, np.hypot(x, y)) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y
        ]
        while heap:
            _, score, pt = heappop(heap)
            if score != g[pt]:
                continue
            if pt == b:
                break
            for dx, dy, d in moves:
                x = pt[0] + dx
                y = pt[1] + dy
                if not (0 < x < 239 and 0 < y < 239):
                    continue
                val = score + d * costs[y, x]
                if val < g.get((x, y), np.inf):
                    g[x, y] = val
                    parent[x, y] = pt
                    heappush(heap, (val + np.hypot(b[0] - x, b[1] - y), val, (x, y)))
        else:
            raise Fault("no A* route")
        route = []
        while pt is not None:
            route.append(self.xy(pt))
            pt = parent[pt]
        path = np.array(route[::-1])
        path[0] = start
        path[-1] = end
        return path
