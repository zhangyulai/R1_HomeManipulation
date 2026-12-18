"""Conservative, offline furniture landmarks from calibrated head exposures.

Uses metric height, shape and material priors for the residential asset set.
No simulator, scene layout, seed, task report, RGB segmentation IDs or known
XY coordinates are used. Positions are expressed in the supplied camera map.
The geometry is descriptive only and must not replace the navigation grid.
"""

from collections import defaultdict
import cv2
import numpy as np
from field.planes import _project
from vision.detector import Frame
from scripts.safety import inside

# Voxelize to avoid giving near or repeated exposures undue influence.
CELL = 0.022


def _regions(points, reach=0.15):
    indices = np.floor(points[:, :2] / CELL).astype(int)
    origin = indices.min(0)
    cells = indices - origin
    if cells.max() > 2000:
        raise ValueError("Inconsistent camera frames")
    grid = np.zeros(cells.max(0) + 1, "uint8")
    grid[tuple(cells.T)] = 1
    n = 1 + 2 * int(0.5 * reach / CELL)
    _, labels = cv2.connectedComponents(cv2.dilate(grid, np.ones((n, n), "uint8")))
    labels = labels[tuple(cells.T)]
    for key in np.unique(labels):
        part = points[labels == key]
        if len(part) < 36:
            continue
        _, first = np.unique(cells[labels == key], axis=0, return_index=True)
        if len(first) >= 28:
            yield part, part[first, :2]


def _box(xy):
    _, _, angle = cv2.minAreaRect(np.ascontiguousarray(xy, "float32"))
    a = np.deg2rad(angle)
    u = np.array([np.cos(a), np.sin(a)])
    R = np.column_stack((u, [-u[1], u[0]]))
    lo, hi = np.percentile(xy @ R, [0.3, 99.7], axis=0)
    length = hi - lo
    if length[0] < length[1]:
        R = R[:, [1, 0]]
        R[:, 1] *= -1
        lo, hi = np.percentile(xy @ R, [0.3, 99.7], axis=0)
    return R @ ((lo + hi) / 2), hi - lo, R


def _landmark(name, p, xy, size, yaw, evidence):
    ids, counts = np.unique(p[:, 4], return_counts=True)
    ok = np.isin(p[:, 4], ids[counts >= 8])
    views = len(ids[counts >= 8])
    if not views:
        return None
    return dict(
        kind="furniture",
        label=name,
        id=name,
        xyz=[*map(float, xy), float(np.median(p[:, 2]))],
        size=list(map(float, size)),
        yaw=float(yaw),
        views=views,
        t=float(p[ok, 3].max()),
        first_seen=float(p[ok, 3].min()),
        evidence=evidence,
    )


def _table(p, xy, extra):
    # Remove isolated oak pixels (wall trim), then connect fragments between
    # the place mats. The table has two rows of light ceramic dishes.
    mid, size, R = _box(xy)
    if not (1.78 < size[0] < 2.38 and 0.72 < size[1] < 1.14):
        return
    q = (extra[:, :2] - mid) @ R
    q = q[(abs(q[:, 0]) < 1.01) & (abs(q[:, 1]) < 0.54)]
    if len(q) < 18 or np.ptp(q[:, 0]) < 1.2 or np.ptp(q[:, 1]) < 0.5:
        return
    # Estimate the centre of symmetry independently from the place settings.
    # Occlusion on the far side often hides part of the oak. Use the more
    # complete edge per axis and a typical six-seat dining table footprint.
    dish_mid = (np.percentile(q, 3, axis=0) + np.percentile(q, 97, axis=0)) * 0.5
    ends = np.array([-0.5 * size, 0.5 * size])
    nominal = np.array([2.2, 1.0])
    offsets = ends - np.array([[-0.5], [0.5]]) * nominal
    sel = np.argmax(abs(ends - dish_mid), axis=0)
    center = offsets[sel, [0, 1]]
    center[size > nominal] = 0
    if np.linalg.norm(center - dish_mid) > 0.15:
        return
    return _landmark(
        "dining_table",
        p,
        mid + R @ center,
        np.maximum(size, nominal),
        np.arctan2(*R[::-1, 0]),
        dict(oak_cells=len(xy), ware_cells=len(q), visible_size_m=size.tolist()),
    )


def _coffee(p, xy, extra):
    # Require a broad arc of the visible, cool-white circular tabletop.
    mid, r = cv2.minEnclosingCircle(np.ascontiguousarray(xy, "float32"))
    mid = np.array(mid)
    if not 0.46 < r < 0.59:
        return
    radial = np.linalg.norm(xy - mid, axis=1)
    rim = xy[radial > r - 0.054] - mid
    angles = np.arctan2(rim[:, 1], rim[:, 0])
    sectors = np.count_nonzero(np.histogram(angles, bins=16, range=(-np.pi, np.pi))[0])
    if sectors < 8 or len(xy) < 110:
        return
    # The warm-coloured cover on the book stack above the circular slab.
    q = np.linalg.norm(extra[:, :2] - mid, axis=1)
    books = int(np.count_nonzero((q < 0.50) & (q > 0.07)))
    if books < 6:
        return
    return _landmark(
        "coffee_table",
        p,
        mid,
        [2 * r, 2 * r],
        0,
        dict(top_cells=len(xy), rim_sectors=sectors, book_cells=books),
    )


def _sofa(p, xy, extra):
    mid, size, R = _box(xy)
    if not (1.76 < size[0] < 2.55 and 0.40 < size[1] < 0.90):
        return
    # An elongated horizontal set of seat cushions with transverse raised arms.
    q = (extra[:, :2] - mid) @ R
    arms = []
    for side in [-1, 1]:
        s = q[(abs(q[:, 1]) < 0.66) & (side * q[:, 0] > 0.98) & (side * q[:, 0] < 1.61)]
        if len(s) < 25:
            continue
        lo, hi = np.percentile(s, [3, 97], axis=0)
        if hi[1] - lo[1] < 0.43 or hi[0] - lo[0] > 0.30:
            continue
        offset = 0.5 * (lo + hi)
        offset[0] -= side * 1.35
        arms.append(offset)
    if not arms:
        return
    center = mid + R @ np.mean(arms, axis=0)
    return _landmark(
        "sofa",
        p,
        center,
        [size[0] + 0.59, size[1] + 0.36],
        np.arctan2(*R[::-1, 0]),
        dict(seat_cells=len(xy), raised_arms=len(arms)),
    )


class Map:
    """Each exposure adds only sparse material observations, never a full image."""

    def __init__(self):
        self._parts = defaultdict(list)
        self.count = 0

    def add(self, frame, t=None):
        seq = self.count
        self.count += 1
        z, cloud = _project(frame)
        z = np.nan_to_num(z)
        kernel = np.ones((3, 3), "uint8")
        flat = (cv2.dilate(z, kernel) - cv2.erode(z, kernel)) < 0.009
        flat &= (frame.depth > 0.52) & (frame.depth < 6.65)
        sm = cv2.GaussianBlur(z, (5, 5), 1.0)
        flat &= abs(cv2.Sobel(sm, cv2.CV_32F, 0, 1, scale=0.125)) < 0.0018
        v, u = np.nonzero(flat & (z > 0.46) & (z < 0.79))
        if not len(v):
            return
        r, g, b = frame.rgb[v, u].astype("float32").T
        h = z[v, u]
        linen = (r > 92) & (r > b * 1.064) & (r < b * 1.39) & (r >= g) & (g >= b)
        tests = dict(
            cool=(abs(h - 0.482) < 0.006) & (b > 112) & (b >= r * 0.997) & (r > b * 0.76),
            books=(abs(h - 0.566) < 0.006) & (r > 94) & (r > g * 1.45) & (b > r * 0.205),
            seat=(abs(h - 0.496) < 0.006) & linen,
            arms=(abs(h - 0.693) < 0.006) & linen,
            oak=(abs(h - 0.755) < 0.005) & (r > 39) & (r > g * 1.26) & (g > b * 1.48),
            ware=(abs(h - 0.783) < 0.005) & (r > 140) & (b > r * 0.65) & (b < r * 1.10),
        )
        mask = np.zeros(z.shape, "uint8")
        for name, match in tests.items():
            if match.sum() < 6:
                continue
            mask[v[match], u[match]] = 1
            p = cloud(mask)
            mask.fill(0)
            keys = np.floor(p[:, :2] / CELL).astype(np.int64)
            _, first = np.unique(keys[:, 0] * 100000 + keys[:, 1], return_index=True)
            data = np.empty((len(first), 5))
            data[:, :3] = p[first]
            data[:, 3] = float(seq if t is None else t)
            data[:, 4] = seq
            self._parts[name].append(data)

    def result(self):
        out = []
        for name, part, fit in [
            ("cool", "books", _coffee),
            ("seat", "arms", _sofa),
            ("oak", "ware", _table),
        ]:
            if not self._parts[name] or not self._parts[part]:
                continue
            evidence = np.concatenate(self._parts[part])
            cells = np.floor(evidence[:, :2] / CELL).astype(int)
            _, first = np.unique(cells, axis=0, return_index=True)
            data = np.concatenate(self._parts[name])
            if name == "oak":
                groups = [p for p, xy in _regions(data) if len(xy) >= 60]
                if not groups:
                    continue
                data = np.concatenate(groups)
            for p, xy in _regions(data, 0.62 if name == "oak" else 0.15):
                obj = fit(p, xy, evidence[first])
                if obj is not None:
                    suffix = sum(e["label"] == obj["label"] for e in out)
                    if suffix:
                        obj["id"] += "_" + str(1 + suffix)
                    out.append(obj)
        return out


def fuse(frames):
    """Iterable of Frame or (time, Frame) observations, in one gravity-aligned map."""
    book = Map()
    for f in frames:
        if isinstance(f, tuple):
            book.add(f[1], f[0])
        else:
            book.add(f)
    return book.result()


def archive(path):
    """Stream a V5 or V4.1 NPZ in sensor order. Only use head-camera inputs."""
    book = Map()
    with np.load(inside(path), allow_pickle=False) as z:
        for i, (camera, t, origin, rotation) in enumerate(
            zip(*[z[k] for k in ("camera", "t", "origin", "rotation")], strict=True)
        ):
            if camera not in ("head", "head_camera"):
                continue
            rgb, d, K = (z[f"{k}_{i:04d}"] for k in ("rgb", "depth", "K"))
            book.add(Frame(rgb, d, K, origin, rotation), t)
    return book.result()


if __name__ == "__main__":
    import argparse, json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    print(json.dumps(archive(parser.parse_args().path), ensure_ascii=False, indent=2))
