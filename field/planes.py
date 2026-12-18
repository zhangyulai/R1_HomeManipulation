"""Recover upright work surfaces in a calibrated RGB-D exposure.

The camera pose supplies gravity and metric scale. No table pose, orientation,
template dimensions, segmentation image or scene state is passed to the fit.
"""

import cv2
import numpy as np


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _fold(a):
    """Represent a rectangle by the edge closest to the world's X axis."""
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def _project(frame):
    # Calibrated depth-sample position in a pixel for this renderer's
    # multisampled depth resolve. Depth is optical Z, not Euclidean distance.
    depth = frame.depth
    rx = (np.arange(depth.shape[1], dtype=np.float32) + 0.375 - float(frame.K[0, 2])) / float(
        frame.K[0, 0]
    )
    ry = (np.arange(depth.shape[0], dtype=np.float32) + 0.875 - float(frame.K[1, 2])) / float(
        frame.K[1, 1]
    )
    a, b, c = frame.rotation[2].astype(np.float32)
    z = float(frame.origin[2]) + depth * (a * rx[None, :] + b * ry[:, None] + c)

    def cloud(mask):
        v, u = np.divmod(np.flatnonzero(mask), depth.shape[1])
        rays = np.column_stack((rx[u], ry[v], np.ones(len(u))))
        return frame.origin + (rays @ frame.rotation.T) * depth[v, u, None]

    return z.astype(np.float32), cloud


def _patches(z, cloud):
    # Ignore the floor, ceiling and unreachable shelves. Find height peaks
    # on locally flat pixels, independently of the number of worktops.
    kernel = np.ones((3, 3), np.uint8)
    flat = (cv2.dilate(z, kernel) - cv2.erode(z, kernel)) < 0.010
    flat &= (z > 0.30) & (z < 1.22)
    gradient = cv2.Sobel(z, cv2.CV_32F, 0, 1, scale=0.125)
    level = flat & (abs(gradient) < 0.0016)
    if flat.sum() < 75:
        return
    hist, _ = np.histogram(z[level], bins=650, range=(0.0, 1.3))
    votes = np.convolve(hist, [1, 2, 1], mode="same")
    # Horizontal planes make narrow peaks. Reject broadband wall
    # and silhouette pixels before scanning any full image candidate.
    contrast = np.median(np.array([np.roll(votes, d) for d in (-7, -5, -3, 3, 5, 7)]), axis=0)
    votes[(votes < contrast * 2.4) | (votes < 120)] = 0
    used = set()
    for peak in np.argsort(-votes):
        if votes[peak] == 0:
            break
        if peak in used:
            continue
        used.update(range(peak - 3, peak + 4))
        z0 = (peak + 0.5) * 0.002
        match = cv2.inRange(z, float(z0 - 0.004), float(z0 + 0.004))
        core = cv2.bitwise_and(flat.astype(np.uint8), match)
        # Grow flat pixels to include the final samples at an apparent edge.
        p = cloud(cv2.bitwise_and(match, cv2.dilate(core, kernel)))
        if len(p) < 115:
            continue
        cells = np.floor((p[:, :2] - p[:, :2].min(0)) / 0.020).astype(int)
        if cells.max() > 1400:
            continue
        grid = np.zeros(cells.max(0) + 1, np.uint8)
        grid[tuple(cells.T)] = 1
        _, labels = cv2.connectedComponents(cv2.dilate(grid, np.ones((11, 11), np.uint8)))
        groups = labels[tuple(cells.T)]
        walls = None
        for idx, n in zip(*np.unique(groups, return_counts=True)):
            if n < 115:
                continue
            pts = p[groups == idx]
            if np.min(np.ptp(pts[:, :2], axis=0)) < 0.35:
                continue
            height = float(np.median(pts[:, 2]))
            if walls is None:
                walls = cloud(cv2.inRange(z, height - 0.034, height - 0.007))
            yield pts, height, walls


def _sides(walls, cam, center, size, yaw):
    """Fit straight visible side faces, robust to depth noise and thin edge bevels."""
    R = _rot(yaw)
    side = (cam - center) @ R
    p = (walls[:, :2] - center) @ R
    result = []
    for j in range(2):
        k = 1 - j
        if abs(side[j]) < size[j] / 2:
            continue
        sign = np.sign(side[j])
        inside = (abs(p[:, j] - sign * size[j] / 2) < 0.026) & (abs(p[:, k]) < size[k] / 2 - 0.012)
        x, y = p[inside, k], p[inside, j]
        if len(x) < 12:
            continue
        for _ in range(3):
            if len(x) < 12 or np.ptp(x) < size[k] * 0.27:
                break
            t = x - x.mean()
            slope = (t @ (y - y.mean())) / (t @ t)
            pos = np.median(y - slope * x)
            err = abs(y - slope * x - pos)
            ok = err < max(0.001, 3.6 * np.median(err))
            x, y = x[ok], y[ok]
        else:
            if np.median(err) < 0.0025 and abs(slope) < 0.15:
                weight = len(x) * np.var(x)
                result.append((j, sign, pos, (-1 if j == 0 else 1) * np.arctan(slope), weight))
    return result


def _visible_edges(frame, mid, size, R, z):
    # Project a ring just outside the proposed footprint. If a putative
    # boundary merely came from occlusion, cropping or a hole in the depth
    # image, the neighbouring rays do not see past that part of the plane.
    t = np.linspace(-0.45, 0.45, 36)
    q = np.empty((4, len(t), 2))
    for i in (0, 1):
        q[2 * i : 2 * i + 2, :, i] = np.array([[-1], [1]]) * (size[i] / 2 + 0.085)
        q[2 * i : 2 * i + 2, :, 1 - i] = size[1 - i] * t
    p = np.column_stack((mid + q.reshape(-1, 2) @ R.T, np.full(q.shape[0] * len(t), z)))
    cam = (p - frame.origin) @ frame.rotation
    uv = cam @ frame.K.T
    u, v = np.round(uv[:, :2] / np.maximum(uv[:, 2:], 0.001) - [0.375, 0.875]).astype(int).T
    h, w = frame.depth.shape
    ok = (u >= 0) & (v >= 0) & (u < w) & (v < h) & (cam[:, 2] > 0)
    ok[ok] = frame.depth[v[ok], u[ok]] > cam[ok, 2] + 0.017
    return ok.reshape(4, -1).mean(1)


def _edge_pad(frame, center, size, R, z):
    # In grazing views the sampling interval on the plane grows rapidly
    # with range. Use the ray-plane intersection Jacobian at each edge.
    corners = (R * size / 2).T
    xy = center + np.vstack((-corners, corners))
    rel = np.column_stack((xy - frame.origin[:2], np.full(4, z - frame.origin[2])))
    if np.min(abs(rel[:, 2])) < 0.03:
        return np.full((2, 2), 0.003)
    rays = frame.rotation[:, :2] / np.diag(frame.K)[:2]
    J = rays[:2] - rel[:, :2, None] / rel[:, 2:, None] * rays[2]
    distance = rel @ frame.rotation[:, 2]
    steps = (np.tile(R.T, (2, 1))[:, None, :] @ J)[:, 0, :]
    footprint = np.linalg.norm(steps, axis=1) * distance
    return 0.003 + np.clip(0.35 * footprint.reshape(2, 2), 0.0, 0.05)


def _fit(frame, pts, z, walls):
    p = pts[:, :2]
    center, size, deg = cv2.minAreaRect(np.ascontiguousarray(p, np.float32))
    yaw = _fold(np.deg2rad(deg))
    center = np.array(center)
    size = np.abs(_rot(np.deg2rad(deg) - yaw)) @ np.array(size)
    # A broad reachability and aspect screen, not a library of table dimensions.
    if size.min() < 0.36 or size.max() > 1.56 or size.max() / size.min() < 1.16:
        return None
    faces = _sides(walls, frame.origin[:2], center, size, yaw)
    if faces:
        yaw = _fold(yaw + np.average([f[3] for f in faces], weights=[f[4] for f in faces]))
    R = _rot(yaw)
    local = (p - center) @ R
    # Robust footprint extents. Compensate for finite pixel footprint and
    # replace directly observed extrema with the fitted physical side planes.
    lo, hi = np.percentile(local, [0.01, 99.99], axis=0)
    pad = _edge_pad(frame, center, size, R, z)
    bounds = np.array([lo - pad[0], hi + pad[1]])
    faces = _sides(walls, frame.origin[:2], center, hi - lo, yaw)
    for axis, sign, edge, _, _ in faces:
        bounds[int(sign > 0), axis] = edge
    size = bounds[1] - bounds[0]
    mid = center + R @ bounds.mean(0)
    cells = np.clip((12 * (local - bounds[0]) / size).astype(int), 0, 11)
    support = np.count_nonzero(np.bincount(12 * cells[:, 0] + cells[:, 1])) / 144
    if support < 0.52 or size.max() / size.min() > 2.6 or not faces:
        return None
    visible = _visible_edges(frame, mid, size, R, z)
    if visible.min() < 0.08 or visible.mean() < 0.52:
        return None
    confidence = float(0.65 * support + 0.22 * min(1, len(pts) / 1600) + 0.13 * bool(faces))
    return dict(
        kind="source" if size[0] < size[1] else "goal",
        desk=[*mid.tolist(), z, *size.tolist()],
        yaw=float(yaw),
        confidence=confidence,
        pixels=len(p),
        faces=len(faces),
    )


def surfaces(frame):
    """Find tables, returning world centres and oriented metric dimensions."""
    z, cloud = _project(frame)
    out = []
    for pts, height, walls in _patches(z, cloud):
        detection = _fit(frame, pts, height, walls)
        if detection:
            out.append(detection)
    return sorted(out, key=lambda s: -s["confidence"])


def free_slots(frame, desk, inset=0.11, yaw=0.0):
    """Return alternative x coordinates after unrotating around the desk centre.

    The matching y is desk[1]-desk[4]/2+inset. Re-evaluate after each
    placement. The proposals are alternatives, not simultaneously free slots.
    """
    x, y, z, w, h = desk
    if not 0.06 <= inset <= h - 0.06:
        return []
    heights, cloud = _project(frame)
    pts = cloud((heights > z - 0.008) & (heights < z + 0.37))
    xy = (pts[:, :2] - [x, y]) @ _rot(yaw)
    xy[:, 1] += h / 2 - inset
    near = (abs(xy[:, 0]) < w / 2 + 0.04) & (abs(xy[:, 1]) < 0.16)
    support = xy[near & (abs(pts[:, 2] - z) < 0.004)]
    barriers = xy[near & (pts[:, 2] > z + 0.009)]
    limit = int((w / 2 - 0.080) / 0.02)
    slots = []
    for j in sorted(range(-limit, limit + 1), key=abs):
        dx = 0.02 * j
        if len(barriers) and np.min((barriers[:, 0] - dx) ** 2 + barriers[:, 1] ** 2) < 0.12**2:
            continue
        contacts = support[(support[:, 0] - dx) ** 2 + support[:, 1] ** 2 < 0.064**2]
        if len(contacts) < 6 or np.ptp(contacts[:, 0]) < 0.067 or min(abs(contacts[:, 1])) > 0.044:
            continue
        slots.append(float(x + dx))
    return slots
