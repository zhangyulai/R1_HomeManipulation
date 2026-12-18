"""Instance-level tabletop survey from calibrated RGB-D, including oblique views."""

import cv2
import numpy as np
from simulation.scene_builder import TASK
from simulation.tabletop import SPECS
from vision.detector import NotFound
from vision.tabletop import HUES, measure
from vision.yolo import iou


def _inside(hsv, name):
    lo, hi = HUES[name]
    h, s, v = hsv.T
    hue = (h >= lo) & (h <= hi) if lo < hi else (h >= lo) | (h <= hi)
    return hue & (s > (128 if name == "cup" else 82)) & (v > 40)


def _clusters(f, desk):
    # Reproject only the layer above the known tabletop. Label XY components in
    # world coordinates so even touching image silhouettes can be separated.
    x, y, z, w, h = desk
    v, u = np.ogrid[: f.depth.shape[0], : f.depth.shape[1]]
    ny = (v + 0.5 - f.K[1, 2]) / f.K[1, 1]
    nx = (u + 0.5 - f.K[0, 2]) / f.K[0, 0]
    az, bz, cz = f.rotation[2]
    above = f.origin[2] - z + (az * nx + bz * ny + cz) * f.depth
    v, u = np.nonzero((above > 0.004) & (above < 0.153))
    cloud = f.world(v, u)
    xy = cloud[:, :2] - [x - w / 2, y - h / 2]
    ok = (xy[:, 0] > 0) & (xy[:, 1] > 0) & (xy[:, 0] < w) & (xy[:, 1] < h)
    if not np.any(ok):
        return
    v, u, cloud = v[ok], u[ok], cloud[ok]
    grid = np.zeros(np.ceil(np.array([h, w]) / 0.008).astype(int) + 2, np.uint8)
    j, i = (xy[ok] / 0.008).astype(int).T
    grid[i, j] = 1
    _, labels = cv2.connectedComponents(cv2.dilate(grid, np.ones((3, 3), np.uint8)))
    groups = labels[i, j]
    hsv = cv2.cvtColor(f.rgb[v, u][None], cv2.COLOR_RGB2HSV)[0]
    for idx, n in zip(*np.unique(groups, return_counts=True)):
        if n < 24:
            continue
        pick = groups == idx
        pts = cloud[pick]
        if np.max(np.ptp(np.percentile(pts[:, :2], [1, 99], axis=0), axis=0)) > 0.104:
            continue
        yield pts, hsv[pick], cv2.boundingRect(np.c_[u[pick], v[pick]].astype(np.int32))


def _rot(yaw):
    a, b = np.cos(yaw), np.sin(yaw)
    return np.array([[a, -b], [b, a]])


def _yaw(pts):
    # Most pairs on the same visible face have the same direction modulo pi/2.
    if len(pts) < 10:
        raise NotFound("No visible carton wall")
    p = pts[np.linspace(0, len(pts) - 1, min(110, len(pts)), dtype=int)]
    i, j = np.triu_indices(len(p), 1)
    d = p[i] - p[j]
    d = d[(d * d).sum(1) > 0.012**2]
    if len(d) < 12:
        raise NotFound("Carton face too narrow")
    angles = (np.arctan2(d[:, 1], d[:, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    counts, edges = np.histogram(angles, bins=180, range=(-np.pi / 4, np.pi / 4))
    a = edges[counts.argmax()] + np.pi / 720
    near = angles[np.abs(angles - a) < 0.009]
    if len(near) < 0.09 * len(angles):
        raise NotFound("Inconsistent carton normals")
    return float(np.median(near))


def _box(cloud, origin, z, *, prior=None, yaw=None):
    sides = cloud[np.abs(cloud[:, 2] - z) < 0.046, :2]
    top = cloud[np.abs(cloud[:, 2] - z - 0.056) < 0.0018, :2]
    if len(top) + len(sides) < 20:
        raise NotFound("Missing carton surface")
    theta = _yaw(sides) if yaw is None else yaw
    R = _rot(theta)
    p = np.vstack((sides, top)) @ R
    face = sides @ R
    lo, hi = np.percentile(p, [0.8, 99.2], axis=0)
    xy = (lo + hi) / 2
    for i, s in enumerate(np.sign(xy - origin[:2] @ R)):
        # A few mixed antialiasing samples at a silhouette may reconstruct
        # well in front of a wall. Locate its dense plane, not the nearest point.
        values = np.sort(face[:, i])
        support = 0
        if len(values):
            stops = np.searchsorted(values, values + 0.00032)
            best = int(np.argmax(stops - np.arange(len(values))))
            support = stops[best] - best
            plane = np.median(values[best : stops[best]])
            if abs(plane - (lo[i] if s > 0 else hi[i])) > 0.012:
                support = 0
        if support >= max(6, 0.05 * len(face)):
            xy[i] = plane + s * 0.03
        elif hi[i] - lo[i] < 0.046:
            if prior is None:
                raise NotFound("Carton edge occluded")
            xy[i] = (np.asarray(prior)[:2] @ R)[i]
    return np.r_[xy @ R.T, z], float(theta)


def _circle(p, origin, name, z):
    band = {"apple": 0.0078, "bottle": 0.024, "cup": 0.033, "can": 0.038}[name]
    p = p[np.abs(p[:, 2] - z) < band, :2]
    if len(p) < 10:
        raise NotFound("Missing round wall")
    r = SPECS[name][0]
    center = np.median(p, axis=0)
    delta = center - origin[:2]
    center += r * delta / max(1e-6, np.linalg.norm(delta))
    for _ in range(12):
        d = center - p
        dist = np.maximum(1e-8, np.linalg.norm(d, axis=1))
        err = dist - r
        J = d / dist[:, None]
        W = J.T / np.hypot(err, 0.00045)
        step = np.linalg.solve(W @ J + np.eye(2) * 1e-4, W @ err)
        center -= step
        if np.linalg.norm(step) < 1e-7:
            break
    good = np.abs(err) < 0.0018
    if good.mean() < 0.54 or np.linalg.norm(np.ptp(p[good], axis=0)) < 0.017:
        raise NotFound("Inconsistent radius")
    return np.r_[center, z]


def survey(frame, detector, desk="A"):
    """Return one proposal per detected object. Unmatched depth proposals have lower scores."""
    table = TASK["table_" + desk]
    hits = detector.predict(frame.rgb)
    results = []
    for cloud, hsv, box in _clusters(frame, table):
        counts = {name: int(_inside(hsv, name).sum()) for name in SPECS}
        name = max(counts, key=counts.get)
        if counts[name] < max(14, 0.18 * len(hsv)):
            continue
        radius, height, _ = SPECS[name]
        z = table[2] + height / 2
        if np.percentile(cloud[:, 2], 98) > z + height / 2 + 0.014:
            continue
        match = max(
            (hit for hit in hits if hit["name"] == name and iou(box, hit["box"]) > 0.15),
            key=lambda hit: iou(box, hit["box"]),
            default=None,
        )
        try:
            if name == "box":
                xyz, yaw = _box(cloud, frame.origin, z)
            else:
                xyz, yaw = _circle(cloud, frame.origin, name, z), 0.0
        except NotFound:
            continue
        if np.any(np.abs(xyz[:2] - table[:2]) > np.array(table[3:5]) / 2 - radius + 0.003):
            continue
        score = match["score"] if match else min(0.49, counts[name] / len(hsv))
        results.append(
            dict(
                name=name,
                xyz=xyz.tolist(),
                yaw=yaw,
                score=float(score),
                box=list(box),
                source="yolo+rgbd" if match else "rgbd",
            )
        )
    return sorted(results, key=lambda e: -e["score"])


def wrist(frame, name, prior, yaw, desk="A"):
    """Refine a selected instance. The head observation identifies the carton axes."""
    prior = np.asarray(prior, dtype=float)
    table = TASK["table_" + desk]
    if name != "box":
        xyz = measure(frame, name, table, prior=prior)[0]
    else:
        hsv = cv2.cvtColor(frame.rgb[::2, ::2], cv2.COLOR_RGB2HSV)
        v, u = np.nonzero(_inside(hsv.reshape(-1, 3), name).reshape(hsv.shape[:2]))
        pts = frame.world(v * 2, u * 2)
        pts = pts[np.linalg.norm(pts[:, :2] - prior[:2], axis=1) < 0.078]
        xyz, _ = _box(pts, frame.origin, table[2] + 0.056, prior=prior, yaw=yaw)
    if not np.all(np.isfinite(xyz)) or np.linalg.norm(xyz - prior) > 0.035:
        raise NotFound("Object outside tracking gate")
    return xyz
