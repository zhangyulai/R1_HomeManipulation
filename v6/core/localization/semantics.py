"""Incremental furniture landmarks in a gravity-aligned RGB-D map.

Only calibrated exposures enter the detector. The furniture set has known
materials and characteristic profile dimensions. No scene coordinates,
layout, segmentation or simulator model are used. Keep reference landmarks
separate from current evidence when revisiting an apartment.
"""

import numpy as np
from v5 import furniture as previous
from field.planes import _project
import cv2

LABELS = ("dining_table", "coffee_table", "sofa")


def _cells(a):
    _, first = np.unique(np.floor(a[:, :2] / previous.CELL).astype(int), axis=0, return_index=True)
    return a[first, :2]


def _rim(p, xy, top, books):
    """Robustly vote for a circular edge, even with most of the top obscured."""
    # A low marble table has a cylindrical rim. Chords give two possible
    # centres. Intersect hypotheses with all the other, independent rim cells.
    radius = 0.53
    if len(xy) < 24 or len(xy) > 1400:
        return
    sample = xy[np.linspace(0, len(xy) - 1, min(len(xy), 21)).astype(int)]
    i, j = np.triu_indices(len(sample), 1)
    u, v = sample[i], sample[j]
    delta = v - u
    length = np.linalg.norm(delta, axis=1)
    ok = (length > 0.36) & (length < 2 * radius)
    if not np.any(ok):
        return
    mid = (u[ok] + v[ok]) * 0.5
    shift = delta[ok][:, ::-1] * np.array([1.0, -1.0])
    shift *= np.sqrt((radius / length[ok]) ** 2 - 0.25)[:, None]
    candidates = np.vstack([mid + shift, mid - shift])
    d2 = ((candidates[:, None] - xy) ** 2).sum(2)
    votes = (abs(d2 - radius**2) < 0.011).sum(1)
    c = candidates[np.argmax(votes)]
    if max(votes) < max(21, len(xy) * 0.32):
        return
    # Refine the centre with measured radial residuals.
    for tol in [0.019, 0.013, 0.011]:
        vec = c - xy
        r = np.linalg.norm(vec, axis=1)
        idx = abs(r - radius) < tol
        if idx.sum() < 20:
            return
        c = c + np.linalg.lstsq(vec[idx] / r[idx, None], radius - r[idx], rcond=None)[0]
    v = xy[idx] - c
    angle = np.arctan2(*v[:, ::-1].T)
    sectors = np.count_nonzero(np.histogram(angle, bins=36, range=(-np.pi, np.pi))[0])
    if sectors < 7:
        return
    inside = np.linalg.norm(top[:, :2] - c, axis=1) < radius + 0.01
    near = np.linalg.norm(books[:, :2] - c, axis=1) < radius - 0.02
    if inside.sum() < 12 and near.sum() < 9 and sectors < 12:
        return
    keep = abs(np.linalg.norm(p[:, :2] - c, axis=1) - radius) < 0.012
    if len(np.unique(p[keep, 4])) < 2 and sectors < 11:
        return
    out = previous._landmark(
        "coffee_table",
        p[keep],
        c,
        [2 * radius] * 2,
        0,
        dict(
            method="rim",
            rim_sectors=int(sectors),
            rim_cells=int(idx.sum()),
            radial_mad_mm=float(np.median(abs(np.linalg.norm(v, axis=1) - radius)) * 1e3),
        ),
    )
    if out:
        out["xyz"][2] = float(np.median(top[inside, 2]) if np.any(inside) else np.max(p[keep, 2]))
    return out


def _couch(p, xy, arms, seat):
    """Backrest and transverse armrests are visible from behind the sofa."""
    mid, size, R = previous._box(xy)
    if not (1.18 < size[0] < 2.50 and 0.018 < size[1] < 0.154):
        return
    # Estimate the longitudinal centre from paired arms, or infer it from
    # the visible end of a single arm. Seats need not be fully observable.
    q = (_cells(arms) - mid) @ R
    y = (_cells(seat) - mid) @ R
    found = []
    signs = []
    for side in [-1, 1]:
        a = q[(abs(q[:, 1]) < 0.86) & (side * q[:, 0] > 0.78) & (side * q[:, 0] < 1.91)]
        if len(a) < 24:
            continue
        lo, hi = np.percentile(a, [4, 96], axis=0)
        if not (0.22 < hi[1] - lo[1] < 1.15 and 0.055 < hi[0] - lo[0] < 0.31):
            continue
        found.append((lo[0] + hi[0]) * 0.5 - side * 1.35)
        signs.append((lo[1] + hi[1]) * 0.5)
    if not found or np.ptp(found) > 0.12:
        return
    dx = float(np.mean(found))
    occupied = y[(abs(y[:, 0] - dx) < 1.22) & (abs(y[:, 1]) < 0.86)]
    gap = np.median(occupied[:, 1]) if len(occupied) > 28 else np.mean(signs)
    if abs(gap) < 0.12 or (len(occupied) < 29 and len(found) < 2 and size[0] < 1.95):
        return
    offset = np.sign(gap) * 0.25
    center = mid + R @ [dx, offset]
    out = previous._landmark(
        "sofa",
        p,
        center,
        [2.95, 1.04],
        np.arctan2(*R[::-1, 0]),
        dict(
            method="backrest", ridge_cells=len(xy), raised_arms=len(found), seat_cells=len(occupied)
        ),
    )
    if out:
        out["xyz"][2] = float(np.median(p[:, 2]) - 0.424)
    return out


class SemanticMap(previous.Map):
    """add(frame,t) updates evidence. result() fits all accumulated evidence.
    For another visit use SemanticMap(previous=old.result()) in the same map frame.
    """

    def __init__(self, previous=None):
        super().__init__()
        if isinstance(previous, dict):
            previous = previous.values()
        self.previous = {obj["label"]: obj for obj in previous or [] if obj["label"] in LABELS}
        self._result = None

    def add(self, frame, t=None):
        super().add(frame, t)
        self._result = None
        z, cloud = _project(frame)
        kernel = np.ones((3, 3), "uint8")
        flat = (cv2.dilate(z, kernel) - cv2.erode(z, kernel)) < 0.012
        v, u = np.nonzero(
            (frame.depth > 0.51)
            & (frame.depth < 7.0)
            & (((z > 0.438) & (z < 0.48)) | (abs(z - 0.92) < 0.005))
        )
        if len(v) == 0:
            return
        r, g, b = frame.rgb[v, u].astype("float32").T
        h = z[v, u]
        linen = (r > 80) & (r > b * 1.048) & (r < b * 1.43) & (r >= g) & (g >= b)
        f = flat[v, u]
        tests = dict(
            ridge=(abs(h - 0.920) < 0.005) & linen & f,
            rim=(h > 0.438) & (h < 0.48) & (b > 118) & (b > r * 0.997) & (r > b * 0.76),
        )
        mask = np.zeros(z.shape, "uint8")
        for name, match in tests.items():
            if match.sum() < 6:
                continue
            mask[v[match], u[match]] = 1
            p = cloud(mask)
            mask.fill(0)
            keys = np.floor(p[:, :2] / previous.CELL).astype(np.int64)
            _, first = np.unique(keys[:, 0] * 100000 + keys[:, 1], return_index=True)
            data = np.empty((len(first), 5))
            data[:, :3] = p[first]
            data[:, 3] = self.count - 1 if t is None else float(t)
            data[:, 4] = self.count - 1
            self._parts[name].append(data)

    def result(self):
        if self._result is not None:
            return self._result
        items = {x["label"]: x for x in super().result()}

        def gather(name):
            return np.concatenate(self._parts[name]) if self._parts[name] else np.empty((0, 5))

        # Fit thin structures before using the more conservative top-only
        # estimates. The detector assumes one instance per furniture class.
        for name, band, fit, reach, a, b in [
            ("coffee_table", "rim", _rim, 0.19, "cool", "books"),
            ("sofa", "ridge", _couch, 0.28, "arms", "seat"),
        ]:
            if not self._parts[band]:
                continue
            proposals = []
            for p, xy in previous._regions(gather(band), reach):
                obj = fit(p, xy, gather(a), gather(b))
                if obj:
                    proposals.append(obj)
            if proposals:
                items[name] = max(proposals, key=lambda item: item["views"])
        self._result = [items[label] for label in LABELS if label in items]
        return self._result

    def changes(self, threshold=0.22):
        # Missing evidence is not proof of removal. Only compare a
        # re-observed label, and suppress one-frame change hypotheses.
        events = []
        for obj in self.result():
            label = obj["label"]
            ref = self.previous.get(label)
            if ref is None or obj["views"] < 2:
                continue
            d = float(np.linalg.norm(np.subtract(obj["xyz"][:2], ref["xyz"][:2])))
            if d >= threshold:
                events.append(
                    dict(
                        kind="moved",
                        label=label,
                        previous=ref["xyz"],
                        xyz=obj["xyz"],
                        distance_m=d,
                        t=obj["t"],
                    )
                )
        return events
