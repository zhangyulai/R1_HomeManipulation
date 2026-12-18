"""YOLO acquisition and short-baseline RGB-D tracking in calibrated wrist views."""

import numpy as np
import cv2
from vision.camera import Cameras
from vision.detector import NotFound, table_height
from simulation.scene_builder import TASK
from simulation.tabletop import SPECS

# HSV inside a detection or a projected 3-D neighbourhood. The trained network
# selects the class and image area, the wrist tracker follows that instance.
HUES = dict(can=(171, 5), bottle=(94, 123), cup=(7, 21), apple=(30, 80), box=(127, 158))


def measure(f, name, desk, *, box=None, prior=None):
    radius, height, _ = SPECS[name]
    z = desk[2] + height * 0.5
    h, w = f.depth.shape
    if box is not None:
        x, y, u, v = box
        x0, x1 = max(0, x - 9), min(w, x + u + 9)
        y0, y1 = max(0, y - 9), min(h, y + v + 9)
    else:
        if prior is None:
            raise NotFound("Missing instance")
        x0, x1, y0, y1 = 0, w, 0, h
    if x0 >= x1 or y0 >= y1:
        raise NotFound("Outside image")
    hsv = cv2.cvtColor(f.rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    lo, hi = HUES[name]
    hue = hsv[:, :, 0]
    inside_hue = ((hue >= lo) & (hue <= hi)) if lo < hi else ((hue >= lo) | (hue <= hi))
    mask = inside_hue & (hsv[:, :, 1] > (128 if name == "cup" else 82)) & (hsv[:, :, 2] > 40)
    v, u = np.nonzero(mask[::2, ::2] if box is None else mask)
    if box is None:
        v, u = v * 2, u * 2
    if len(v) < 18:
        raise NotFound("No matching surface colour")
    cloud = f.world(v + y0, u + x0)
    keep = (
        np.isfinite(cloud).all(axis=1)
        & (abs(cloud[:, 0] - desk[0]) < desk[3] / 2)
        & (abs(cloud[:, 1] - desk[1]) < desk[4] / 2)
    )
    if prior is not None:
        keep &= np.linalg.norm(cloud[:, :2] - np.asarray(prior)[:2], axis=1) < 0.078
    cloud = cloud[keep]
    if name == "box":
        # The carton is upright with edges parallel to the table. Top corners
        # and the two visible side planes are independent depth constraints.
        top = cloud[np.abs(cloud[:, 2] - (z + height / 2)) < 0.0017, :2]
        sides = cloud[np.abs(cloud[:, 2] - z) < 0.043, :2]
        if len(top) < 20 and len(sides) < 30:
            raise NotFound("No box planes")
        pts = np.vstack([top, sides])
        low, high = np.percentile(pts, [0.5, 99.5], axis=0)
        mid = (high + low) / 2
        for axis in (0, 1):
            if high[axis] - low[axis] < 0.045:
                if prior is None:
                    raise NotFound("Occluded box edge")
                mid[axis] = prior[axis]
            if len(sides) > 10:
                sign = np.sign(mid[axis] - f.origin[axis])
                plane = low[axis] if sign > 0 else high[axis]
                slab = sides[abs(sides[:, axis] - plane) < 0.0016, axis]
                if len(slab) > len(sides) * 0.12 and sign:
                    mid[axis] = np.median(slab) + sign * radius
        err = abs(high - low - 2 * radius)
    else:
        band = {"apple": 0.0078, "bottle": 0.024, "cup": 0.033, "can": 0.038}[name]
        pts = cloud[np.abs(cloud[:, 2] - z) < band, :2]
        if len(pts) < 18:
            raise NotFound("Missing grasp band")
        if len(pts) > 1800:
            pts = pts[np.linspace(0, len(pts) - 1, 1800, dtype=int)]
        # Known-radius robust circle fit in the horizontal section.
        mid = np.median(pts, axis=0)
        vec = mid - f.origin[:2]
        mid += radius * vec / max(1e-6, np.linalg.norm(vec))
        for _ in range(10):
            delta = mid - pts
            dist = np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
            err = dist - radius
            J = delta / dist[:, None]
            W = J.T / np.hypot(err, 0.0006)
            step = np.linalg.solve(W @ J + np.eye(2) * 1e-4, W @ err)
            mid -= step
            if np.linalg.norm(step) < 1e-7:
                break
        valid = abs(err) < 0.002
        if np.mean(valid) < 0.57 or np.linalg.norm(np.ptp(pts[valid], axis=0)) < 0.023:
            raise NotFound("Inconsistent surface")
    if (
        not np.all(np.isfinite(mid))
        or abs(mid[0] - desk[0]) > desk[3] / 2 - radius
        or abs(mid[1] - desk[1]) > desk[4] / 2 - radius
    ):
        raise NotFound("Invalid depth")
    return np.r_[mid, z], int(len(pts)), float(np.median(abs(err)) * 1000)


class Tracker:
    def __init__(self, m, name, detector, store=False):
        self.name = name
        self.cameras = Cameras(m)
        self.detector = detector
        self.targets = {}
        self.events = []
        self.images = []
        self.archive = store
        self.detections = []
        self.obstacles = []
        self.table = list(TASK["table_A"])
        self.intercept = None

    def capture(self, d, cam, stage):
        f = self.cameras.capture(d, cam + "_camera")
        if self.intercept:
            f = self.intercept(f, stage, len(self.events))
        return f

    def event(self, d, stage, cam, f, xyz, n, err, score=None):
        row = dict(
            stage=stage,
            time_s=round(d.time, 6),
            camera=cam + "_camera",
            xyz=xyz.tolist(),
            pixel=f.project(xyz).tolist(),
            samples=n,
            fit_error_mm=err,
            score=score,
        )
        self.events.append(row)
        if self.archive:
            self.images.append(f)
        return xyz

    def head(self, d, desk="A", stage="acquire"):
        f = self.capture(d, "head", stage)
        detections = self.detector.predict(f.rgb)
        self.detections.append(dict(stage=stage, time_s=round(d.time, 6), boxes=detections))
        candidates = []
        other = []
        table = list(TASK["table_" + desk])
        for hit in detections:
            try:
                xyz, n, err = measure(f, hit["name"], table, box=hit["box"])
            except NotFound:
                continue
            if hit["name"] == self.name:
                candidates.append((xyz, n, err, hit["score"]))
            else:
                other.append(xyz.tolist())
        if not candidates:
            raise NotFound("Requested object not found by YOLO + depth")
        if any(np.linalg.norm(c[0] - candidates[0][0]) > 0.03 for c in candidates[1:]):
            raise NotFound("Ambiguous target")
        xyz, n, err, score = candidates[0]
        table[2] = table_height(f, xyz[:2], table[2])
        xyz[2] = table[2] + SPECS[self.name][1] / 2
        if desk == "A":
            self.table = table
            self.obstacles = other
        self.targets[stage] = xyz.tolist()
        return self.event(d, stage, "head", f, xyz, n, err, score)

    def wrist(self, d, side, prior, stage="tracking"):
        cam = side + "_wrist"
        f = self.capture(d, cam, stage)
        xyz, n, err = measure(f, self.name, self.table, prior=prior)
        if np.linalg.norm(xyz - prior) > 0.035:
            raise NotFound("Object left tracking gate")
        return self.event(d, stage, cam, f, xyz, n, err)

    def report(self):
        return dict(
            method="YOLO grid head + wrist RGB-D surface fit",
            observations=self.events,
            detections=self.detections,
            targets_world_m=self.targets,
        )

    def close(self):
        self.cameras.close()
