"""Calibrated depth-only tabletop localisation and placement clearance.

No MuJoCo model, segmentation masks, object labels or global layout are inputs.
The world frame is supplied by the camera calibration on the RGB-D exposure.
"""

import cv2
import numpy as np

HEIGHT = 0.740
SHAPES = {"source": np.array([0.70, 1.20]), "goal": np.array([1.0, 0.60])}


def _cloud(frame, low, high):
    """Reconstruct only a height slice of an optical-Z image."""
    depth = frame.depth
    v, u = np.ogrid[: depth.shape[0], : depth.shape[1]]
    fx, fy = frame.K[0, 0], frame.K[1, 1]
    a, b, c = frame.rotation[2]
    z = frame.origin[2] + depth * (
        a * (u + 0.5 - frame.K[0, 2]) / fx + b * (v + 0.5 - frame.K[1, 2]) / fy + c
    )
    # In the project's multisampled renderer, the depth resolve uses a
    # subpixel sample. Test its plane support against centred depth rays
    # (e.g. non-MSAA). Without this calibration, far edges drift with range.
    correction = depth * (-0.125 * a / fx + 0.375 * b / fy)
    offset = (0.0, 0.0)
    if np.count_nonzero(abs(z + correction - HEIGHT) < 0.00025) > np.count_nonzero(
        abs(z - HEIGHT) < 0.00025
    ):
        offset = (-0.125, 0.375)
        z += correction
    v, u = np.nonzero((z >= low) & (z <= high) & (depth > 0))
    pix = np.column_stack((u + 0.5 + offset[0], v + 0.5 + offset[1], np.ones(len(u))))
    rays = pix @ (frame.rotation @ np.linalg.inv(frame.K)).T
    return v, u, frame.origin + rays * depth[v, u, None]


def _face(walls, axis, estimate, other, width):
    # A resolved vertical face is much more precise than the last pixel of
    # a receding tabletop, especially at low incidence angles.
    slab = walls[
        (abs(walls[:, axis] - estimate) < 0.22)
        & (abs(walls[:, 1 - axis] - other) < width / 2 + 0.03)
    ]
    if len(slab) < 10:
        return None
    vals = np.sort(slab[:, axis])
    stops = np.searchsorted(vals, vals + 0.0006)
    start = int(np.argmax(stops - np.arange(len(vals))))
    n = stops[start] - start
    if n < max(9, 0.016 * len(vals)):
        return None
    plane = np.median(vals[start : stops[start]])
    surface = slab[abs(slab[:, axis] - plane) < 0.0006]
    if (
        np.ptp(surface[:, 1 - axis]) < min(0.15, 0.25 * width)
        or np.ptp(surface[:, 2]) < 0.006
    ):
        return None
    return plane


def surfaces(frame):
    """Each entry is an axis-aligned metric desk [x, y, z, width, depth]."""
    v, u, p = _cloud(frame, HEIGHT - 0.042, HEIGHT + 0.001)
    plane = abs(p[:, 2] - HEIGHT) < 0.00055
    mask = np.zeros(frame.depth.shape, np.uint8)
    mask[v[plane], u[plane]] = 1
    walls = p[(p[:, 2] < HEIGHT - 0.006) & (p[:, 2] > HEIGHT - 0.038)]
    # Discard isolated depth samples and vertical contours. In *metric*
    # coordinates disconnected patches from either side of an occluder can
    # then be joined without fusing nearby silhouettes at different ranges.
    connected = cv2.dilate(
        cv2.erode(mask, np.ones((2, 2), np.uint8)), np.ones((3, 3), np.uint8)
    )
    xy = p[plane, :2][connected[v[plane], u[plane]] > 0]
    if len(xy) < 95:
        return []
    cells = np.floor((xy - xy.min(axis=0)) / 0.025).astype(int)
    grid = np.zeros(cells.max(axis=0) + 1, np.uint8)
    grid[tuple(cells.T)] = 1
    _, labels = cv2.connectedComponents(cv2.dilate(grid, np.ones((17, 17), np.uint8)))
    ids = labels[tuple(cells.T)]
    proposals = []
    for label, n in zip(*np.unique(ids, return_counts=True)):
        if n < 95:
            continue
        points = xy[ids == label]
        lo, hi = np.percentile(points, [0.005, 99.995], axis=0)
        span = hi - lo
        if span.min() < 0.35:
            continue
        candidates = []
        for name, size in SHAPES.items():
            if (span > size + 0.04).any() or (span < size * 0.73).any():
                continue
            center = (lo + hi) * 0.5
            faces = 0
            for axis in range(2):
                sign = np.sign(frame.origin[axis] - center[axis])
                side = center[axis] + sign * size[axis] / 2
                value = None
                if (
                    sign
                    and abs(frame.origin[axis] - center[axis]) >= size[axis] / 2 - 0.01
                ):
                    value = _face(walls, axis, side, center[1 - axis], size[1 - axis])
                if value is not None:
                    center[axis] = value - sign * size[axis] / 2
                    faces += 1
                elif span[axis] < size[axis] - 0.054:
                    break
            else:
                if np.any(np.abs(points - center) > size / 2 + 0.055):
                    continue
                cells = np.clip(
                    np.floor(12 * (points - center) / size + 6).astype(int), 0, 11
                )
                support = (
                    np.count_nonzero(np.bincount(cells[:, 0] * 12 + cells[:, 1])) / 144
                )
                if support < 0.43:
                    continue
                score = (
                    0.50 * min(1, support)
                    + 0.34 * np.mean(np.minimum(1, span / size))
                    + 0.08 * faces
                )
                candidates.append(
                    dict(
                        kind=name,
                        desk=[*center.tolist(), HEIGHT, *size.tolist()],
                        confidence=float(score),
                        pixels=int(len(points)),
                        faces=faces,
                    )
                )
        if candidates:
            proposals.append(max(candidates, key=lambda x: x["confidence"]))
    results = []
    for p in sorted(proposals, key=lambda x: -x["confidence"]):
        if all(
            np.linalg.norm(np.subtract(p["desk"][:2], q["desk"][:2])) > 0.20
            for q in results
        ):
            results.append(p)
    return results


def free_slots(frame, desk, inset=0.11):
    """Alternative placement x values in metres for one object, centre first.

    Each proposal uses y = desk[1] - desk[4]/2 + inset. Visible support is
    required. Re-observe after a placement before proposing another one.
    """
    x, y, z, w, h = desk
    y0 = y - h / 2 + inset
    _, _, cloud = _cloud(frame, z - 0.006, z + 0.36)
    points = cloud[
        (abs(cloud[:, 0] - x) < w / 2 + 0.04) & (abs(cloud[:, 1] - y0) < 0.15)
    ]
    support = points[abs(points[:, 2] - z) < 0.001, :2]
    obstacles = points[points[:, 2] > z + 0.006, :2]
    limit = int(np.floor((w / 2 - 0.08) / 0.02 + 1e-6))
    result = []
    for i in sorted(range(-limit, limit + 1), key=abs):
        candidate = x + 0.02 * i
        if (
            len(obstacles)
            and np.min((obstacles[:, 0] - candidate) ** 2 + (obstacles[:, 1] - y0) ** 2)
            < 0.115**2
        ):
            continue
        contacts = support[
            (support[:, 0] - candidate) ** 2 + (support[:, 1] - y0) ** 2 < 0.064**2
        ]
        if len(contacts) < 6 or np.ptp(contacts[:, 0]) < 0.065:
            continue
        if np.min(abs(contacts[:, 1] - y0)) > 0.045:
            continue
        result.append(float(candidate))
    return result
