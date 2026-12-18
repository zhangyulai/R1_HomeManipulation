"""Offline completion of a V5.1 furniture inventory from an entire RGB-D map.

Only calibrated XYZ in metres (Z up), RGB, exposure times and existing
landmarks enter this module. Shape, material and place-setting priors are
specific to these residential assets. No updates are sent to the robot.
"""

import cv2
import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.spatial import cKDTree

VOXEL = 0.023


def _samples(cloud, times):
    p = np.asarray(cloud, float)
    t = np.asarray(times, float)
    if t.ndim != 1 or p.shape != (len(t), 6):
        raise ValueError("Expected N x 6 XYZRGB and N exposure timestamps")
    valid = np.isfinite(p).all(axis=1) & np.isfinite(t)
    p, t = p[valid], t[valid]
    if not len(t):
        return p, t
    if p[:, 3:].min() < 0 or p[:, 3:].max() > 255:
        raise ValueError("RGB must be in [0,255]")
    # Count a sampled surface once even if the robot stopped nearby.
    cells = np.floor(p[:, :3] / VOXEL).astype(np.int64)
    cells -= cells.min(0)
    keys = np.ravel_multi_index(cells.T, cells.max(0) + 1)
    _, index = np.unique(keys, return_index=True)
    return p[index], t[index]


def _groups(p, mask, cell, kernel):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return
    pix = np.floor(p[indices, :2] / cell).astype(int)
    pix -= pix.min(0)
    shape = pix.max(0) + 1
    if np.max(shape) > 2048:
        raise ValueError("Inconsistent metric cloud scale")
    grid = np.zeros(shape, np.uint8)
    grid[tuple(pix.T)] = 1
    group = label(maximum_filter(grid, size=kernel))[0][tuple(pix.T)]
    for key in np.unique(group):
        yield indices[group == key]


def _item(name, center, z, size, yaw, t, seen, **evidence):
    # This is a whole-session fit. Availability is deliberately the END of
    # the archive, not the first time that the camera saw a contributing pixel.
    observed = t[seen]
    return dict(
        label=name,
        id=name,
        kind="furniture",
        source="offline_cloud",
        t=float(t.max()),
        first_seen=float(observed.min()),
        last_seen=float(observed.max()),
        views=len(np.unique(observed)),
        xyz=[*map(float, center), float(z)],
        yaw=float(yaw),
        size=list(size),
        evidence=evidence,
    )


def _axes(xy):
    """Vote for a vertical upholstery face and its orthogonal complement."""
    # A bounding rectangle alone can cut diagonally across a partially
    # observed L-shaped backrest and arm. Find a supported face first.
    theta = np.deg2rad(np.arange(180))
    scores = []
    for a in theta:
        offset = xy @ [np.cos(a), np.sin(a)]
        counts = np.bincount(np.rint((offset - offset.min()) / 0.018).astype(int))
        scores.append(np.max(counts + np.r_[counts[1:], 0]))
    a = theta[np.argmax(scores)]
    u = np.array([np.cos(a), np.sin(a)])
    axes = np.column_stack([u, [-u[1], u[0]]])
    length = np.ptp(xy @ axes, axis=0)
    if length[0] < length[1]:
        axes = axes @ np.array([[0, -1], [1, 0]])
    return axes


def _sofa(p, t):
    x, y, z, r, g, b = p.T
    fabric = (r > b * 1.037) & (r < b * 1.40) & (r >= g) & (g >= b) & (r > 45)
    mask = fabric & (z > 0.22) & (z < 0.695)
    # Exclude painted walls continuing above the cushion silhouette.
    high = p[(z > 0.965) & (z < 1.42), :2]
    if len(high):
        mask[mask] = cKDTree(high).query(p[mask, :2])[0] > 0.115
    # Bridge partial views, but test the tighter connected components too:
    # a coarse footprint can accidentally join two low adjacent surfaces.
    groups = [idx for width in (5, 3) for idx in _groups(p, mask, 0.078, width)]
    for idx in sorted(groups, key=len, reverse=True):
        if len(idx) < 150:
            break
        h = z[idx]
        seat = abs(h - 0.496) < 0.008
        arm = abs(h - 0.693) < 0.008
        if seat.sum() < 10 or np.ptp(h) < 0.33 or len(np.unique(t[idx])) < 4:
            continue
        xy = p[idx, :2]
        axes = _axes(xy)
        q = xy @ axes
        lo, hi = np.percentile(q, [0.5, 99.5], axis=0)
        span = hi - lo
        if not (1.56 < span[0] < 3.18 and 0.58 < span[1] < 1.20):
            continue
        # A hidden arm may truncate the measured span. Anchor nominal
        # dimensions to the better-supported exposed end of that axis.
        center = 0.5 * (hi + lo)
        size = [2.95, 1.04]
        for j, width in enumerate(size):
            if span[j] < 0.93 * width:
                left = q[:, j] < lo[j] + 0.06
                right = q[:, j] > hi[j] - 0.06
                if left.sum() > right.sum():
                    center[j] = np.median(q[left, j]) + width / 2
                else:
                    center[j] = np.median(q[right, j]) - width / 2
        return _item(
            "sofa",
            axes @ center,
            np.median(h[seat]),
            size,
            np.arctan2(*axes[::-1, 0]),
            t,
            idx,
            method="upholstery_faces",
            voxels=len(idx),
            seat_cells=int(seat.sum()),
            arm_cells=int(arm.sum()),
            observed_span_m=span.tolist(),
        )


def _pieces(p, mask, width, need):
    result = []
    for idx in _groups(p, mask, 0.04, 3):
        side = np.ptp(p[idx, :2], axis=0)
        if len(idx) >= need and side.max() <= width and side.min() > 0.1 * width:
            result.append((p[idx, :2].min(0) + p[idx, :2].max(0)) * 0.5)
    return np.array(result).reshape(-1, 2)


def _dining(p, t):
    """Each plate and adjacent ceramic cup proposes a table pose.

    Both rows have the same place setting up to rotation by pi. Check
    every proposed seat assignment against tabletop edges and chair backs.
    """
    x, y, z, r, g, b = p.T
    top = (abs(z - 0.755) < 0.0035) & (r > g * 1.26) & (g > b * 1.45)
    chairs = (z > 0.77) & (z < 0.97) & (r > 1.3 * g) & (g > 1.38 * b)
    plates = _pieces(
        p, (abs(z - 0.7835) < 0.004) & (r > 115) & (b > 0.65 * r) & (b < 1.10 * r), 0.222, 4
    )
    cups = _pieces(
        p,
        (z > 0.759) & (z < 0.847) & (r < 0.75 * g) & (b > 0.93 * g) & (b < 1.30 * g),
        0.097,
        3,
    )
    oak = np.flatnonzero(top)
    backs = p[chairs, :2]
    best = None
    for plate in plates:
        for cup in cups:
            if not 0.133 < np.linalg.norm(cup - plate) < 0.248:
                continue
            heading = np.arctan2(*(cup - plate)[::-1]) + np.arctan2(0.066, 0.182)
            for yaw in heading + np.deg2rad(np.arange(-14, 15, 2)):
                u = np.array([np.cos(yaw), np.sin(yaw)])
                R = np.column_stack([u, [-u[1], u[0]]])
                for along in (-0.69, 0, 0.69):
                    center = plate - R @ [along, 0.323]
                    q = np.abs((p[oak, :2] - center) @ R)
                    keep = (q[:, 0] < 1.16) & (q[:, 1] < 0.55)
                    if keep.sum() < 45:
                        continue
                    edge = int((np.abs(q[keep] - [1.12, 0.52]).min(1) < 0.035).sum())
                    back = np.abs((backs - center) @ R)
                    count = int(((abs(back[:, 1] - 1.02) < 0.087) & (back[:, 0] < 0.96)).sum())
                    if count < 15 or edge < 5:
                        continue
                    a, b0 = np.abs((plates - center) @ R).T
                    matched = int(
                        (
                            (abs(b0 - 0.323) < 0.085)
                            & (abs((a + 0.345) % 0.69 - 0.345) < 0.089)
                            & (a < 0.78)
                        ).sum()
                    )
                    score = keep.sum() + 3 * edge + 15 * matched + 0.30 * count
                    if best is None or score > best[0]:
                        best = (score, center, yaw, oak[keep], matched, edge, count)
    if best is not None:
        _, center, yaw, seen, matched, edge, count = best
        if len(np.unique(t[seen])) >= 3:
            return _item(
                "dining_table",
                center,
                np.median(z[seen]),
                [2.24, 1.04],
                yaw,
                t,
                seen,
                method="place_settings",
                plate_matches=matched,
                oak_cells=len(seen),
                edge_cells=edge,
                chair_cells=count,
            )


def _coffee(p, t):
    """Find a low white circular top supported by a raised book cluster."""
    x, y, z, r, g, b = p.T
    book = (r > 82) & (r > g * 1.45) & (b > r * 0.205) & (abs(z - 0.566) < 0.005)
    top = (abs(z - 0.482) < 0.007) & (b > 112) & (b > r * 0.986) & (r > b * 0.76)
    rim = (z > 0.438) & (z < 0.478) & (b > 115) & (b > r * 0.986) & (r > b * 0.76)
    slab = np.flatnonzero(top | rim)
    for idx in sorted(_groups(p, book, 0.06, 3), key=len, reverse=True):
        if len(idx) < 7:
            break
        xy = p[idx, :2]
        if not 0.105 < np.ptp(xy, axis=0).max() < 0.46:
            continue
        mid = 0.5 * (xy.min(0) + xy.max(0))
        seen = slab[np.linalg.norm(p[slab, :2] - mid, axis=1) < 0.81]
        if top[seen].sum() < 12 or len(np.unique(t[seen])) < 3:
            continue
        surface = p[seen, :2]
        center, radius = cv2.minEnclosingCircle(np.ascontiguousarray(surface, np.float32))
        if not 0.465 < radius < 0.558 or np.linalg.norm(center - mid) > 0.43:
            continue
        radial = np.linalg.norm(surface - center, axis=1)
        if (radial > 0.44).sum() < 5:
            continue
        return _item(
            "coffee_table",
            center,
            np.median(z[seen[top[seen]]]),
            [1.06, 1.06],
            0,
            t,
            seen,
            method="book_and_slab",
            surface_cells=len(seen),
            book_cells=len(idx),
            observed_radius_m=float(radius),
        )


def enhance(cloud_xyzrgb, cloud_t, furniture=()):
    """Return original labels plus measured missing classes. Never override a detection."""
    items = list(furniture)
    present = {item["label"] for item in items}
    p, t = _samples(cloud_xyzrgb, cloud_t)
    if len(p):
        for name, fit in (
            ("sofa", _sofa),
            ("dining_table", _dining),
            ("coffee_table", _coffee),
        ):
            if name not in present:
                hit = fit(p, t)
                if hit is not None:
                    items.append(hit)
    return items
