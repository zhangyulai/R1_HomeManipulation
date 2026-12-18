"""Global RGB-D registration between two gravity-aligned, unrelated odometry frames.

The only inputs are camera images, calibration and estimated frame extrinsics.
A RootSIFT index proposes metric landmarks. Two-point SE(2) consensus over
several views is followed by projective depth verification on independent
surfels. No near-pose gate, yaw window or simulator state is used.
"""

from collections import deque
from dataclasses import replace
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from field.localization import _rz, _surface_samples
from scripts.safety import inside


def _calibrate(f):
    # The 4x MSAA depth sample in this renderer is at (3/8,7/8), while RGB
    # feature coordinates are already calibrated at the pixel centre.
    k = f.K.astype(float, copy=True)
    k[:2, 2] += [0.125, -0.375]
    return replace(f, K=k)


def _landmarks(f):
    gray = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY)
    points, desc = cv2.SIFT_create(nfeatures=1600, contrastThreshold=0.015).detectAndCompute(
        gray, None
    )
    if desc is None:
        return
    uv = np.array([p.pt for p in points])
    u, v = uv.round().astype(int).T
    h, w = gray.shape
    ids = np.flatnonzero((u >= 2) & (u < w - 2) & (v >= 2) & (v < h - 2))
    u, v = u[ids], v[ids]
    patch = f.depth[v[:, None] + [0, -1, 1, 0, 0], u[:, None] + [0, 0, 0, -1, 1]]
    ok = (patch.min(1) > 0.6) & (patch.max(1) < 6.6) & (np.ptp(patch, axis=1) < 0.1)
    ids, patch = ids[ok], patch[ok]
    # Use local depth slopes to lift subpixel keypoint centres. Reject the
    # repeated wood texture on the floor and very low moving foreground.
    du, dv = (uv[ids] - np.rint(uv[ids])).T
    z = patch[:, 0] + 0.5 * (
        (du + 0.125) * (patch[:, 4] - patch[:, 3]) + (dv - 0.375) * (patch[:, 2] - patch[:, 1])
    )
    ray = np.column_stack((uv[ids] + 0.5, np.ones(len(ids)))) @ np.linalg.inv(f.K).T
    xyz = f.origin + (ray * z[:, None]) @ f.rotation.T
    keep = np.isfinite(xyz).all(1) & (xyz[:, 2] > 0.14) & (xyz[:, 2] < 3.3)
    if keep.sum() < 5:
        return
    desc = desc[ids[keep]]
    return xyz[keep], np.sqrt(desc / np.maximum(1.0, desc.sum(axis=1, keepdims=True)))


class Atlas:
    """Historical landmarks in the original odometry frame, ready to persist."""

    def __init__(self):
        self.frames = []
        self.xyz = []
        self.desc = []
        self.surfaces = []

    def __len__(self):
        return len(self.frames)

    def add(self, frame, t):
        origin, direction = frame.origin, frame.rotation[:, 2]
        if any(
            np.linalg.norm(row[1:4] - origin) < 0.14 and row[4:] @ direction > 0.98
            for row in self.frames
        ):
            return False
        extraction = _landmarks(frame)
        if extraction is None:
            return False
        xyz, desc = extraction
        self.xyz.append(xyz.astype(np.float32))
        self.desc.append(desc)
        self.surfaces.append(_surface_samples(_calibrate(frame)).astype(np.float32))
        self.frames.append(np.r_[float(t), origin, direction])
        return True

    def save(self, path):
        if not self.frames:
            raise ValueError("Cannot persist an empty atlas")
        path = inside(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            try:
                np.savez_compressed(
                    file,
                    version=1,
                    frames=np.array(self.frames),
                    xyz=np.vstack(self.xyz),
                    desc=np.vstack(self.desc),
                    surfaces=np.vstack(self.surfaces),
                    offsets=np.cumsum(list(map(len, self.xyz))),
                    stops=np.cumsum(list(map(len, self.surfaces))),
                )
                file.close()
                inside(file.name).replace(path)
            finally:
                inside(file.name).unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path):
        g = cls()
        with np.load(inside(path), allow_pickle=False) as src:
            if int(src["version"]) != 1:
                raise ValueError("Unsupported atlas")
            g.frames = list(src["frames"])
            g.xyz = np.split(src["xyz"], src["offsets"][:-1])
            g.desc = np.split(src["desc"], src["offsets"][:-1])
            g.surfaces = np.split(src["surfaces"], src["stops"][:-1])
        return g


def _fit(p, q):
    a, b = p.mean(0), q.mean(0)
    h = (p - a).T @ (q - b)
    angle = np.arctan2(h[0, 1] - h[1, 0], h.trace())
    return np.r_[b - _rz(angle)[:2, :2] @ a, angle]


def _consensus(p, q):
    """Deterministic pair enumeration on high-scoring matches; always fit rigidly."""
    i, j = np.triu_indices(min(len(p), 96), 1)
    v, w = p[j] - p[i], q[j] - q[i]
    norm = np.linalg.norm(v, axis=1)
    good = (norm > 0.32) & (np.abs(norm - np.linalg.norm(w, axis=1)) < 0.055)
    if not good.any():
        return
    a, v, w = i[good], v[good], w[good]
    angle = np.arctan2(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0], (v * w).sum(1))
    c, s = np.cos(angle), np.sin(angle)
    R = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    t = q[a] - np.einsum("nij,nj->ni", R, p[a])
    # Avoid evaluating the same place thousands of times on a near-repeat view.
    _, ids = np.unique(
        np.round(np.column_stack((t / 0.008, angle / 0.004))), axis=0, return_index=True
    )
    best = 0
    for group in np.array_split(ids, max(1, len(ids) // 140)):
        err = p @ R[group].transpose(0, 2, 1) + t[group, None, :] - q
        scores = np.maximum(0, 1 - (err**2).sum(2) / 0.04**2)
        k = scores.sum(1).argmax()
        if scores[k].sum() > best:
            best = scores[k].sum()
            mask = scores[k] > 0
    if best < 5:
        return
    for gate in [0.034, 0.026, 0.022]:
        if mask.sum() < 6:
            return
        pose = _fit(p[mask], q[mask])
        err = p @ _rz(pose[2])[:2, :2].T + pose[:2] - q
        mask = (err**2).sum(1) < gate**2
    if mask.sum() < 6 or np.linalg.norm(p[mask].std(0)) < 0.22:
        return
    return _fit(p[mask], q[mask]), mask


def _depth(cloud, frames, prior):
    """Align the estimated camera rays to old surfaces without a model or mesh."""
    pose = prior.copy()
    for band in [0.035, 0.018, 0.009, 0.005, 0.003]:
        R = _rz(pose[2])
        shift = np.r_[pose[:2], 0.0]
        H = np.zeros((3, 3))
        rhs = np.zeros(3)
        residuals = []
        for f in frames:
            origin = shift + R @ f.origin
            rotation = R @ f.rotation
            h, w = f.depth.shape
            local = (cloud[:, :3] - origin) @ rotation
            uv = local @ f.K.T
            u, v = (uv[:, :2] / np.maximum(local[:, 2:], 0.1)).astype(int).T
            ids = np.flatnonzero(
                (local[:, 2] > 0.65) & (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            )
            u, v = u[ids], v[ids]
            z = f.depth[v, u]
            rgb = np.mean(abs(f.rgb[v, u] - cloud[ids, 6:]), axis=1)
            keep = (abs(z - local[ids, 2]) < max(0.025, band * 3)) & (rgb < 60)
            ids, u, v, z, rgb = ids[keep], u[keep], v[keep], z[keep], rgb[keep]
            rays = np.column_stack((u + 0.5, v + 0.5, np.ones(len(u)))) @ np.linalg.inv(f.K).T
            measured = origin + (rays * z[:, None]) @ rotation.T
            n = cloud[ids, 3:6]
            residual = np.sum((measured - cloud[ids, :3]) * n, axis=1)
            weights = 1 / ((1 + (residual / band) ** 2) * (1 + (rgb / 28) ** 2))
            arm = measured - shift
            J = np.column_stack((n[:, :2], arm[:, 0] * n[:, 1] - arm[:, 1] * n[:, 0]))
            H += (J.T * weights) @ J
            rhs -= J.T @ (residual * weights)
            residuals.extend(abs(residual[weights > 0.3]))
        if len(residuals) < 60:
            return
        pose += np.linalg.solve(H + np.diag([2, 2, 8]), rhs)
    return (
        pose,
        len(residuals),
        float(1000 * np.median(residuals)),
        float(np.linalg.eigvalsh(H).min()),
    )


class Matcher:
    """Feed successive views of the new session, all in that session's local frame."""

    def __init__(self, atlas):
        if not len(atlas):
            raise ValueError("Empty historical atlas")
        self.xyz = np.vstack(atlas.xyz)
        desc = np.vstack(atlas.desc)
        self.index = cv2.flann_Index(desc, dict(algorithm=1, trees=4))
        self.desc = desc
        cloud = np.vstack(atlas.surfaces)
        _, ids = np.unique(np.round(cloud[:, :3] / 0.025), axis=0, return_index=True)
        self.cloud = cloud[ids]
        self.history = deque(maxlen=6)

    def _pairs(self, f):
        extracted = _landmarks(f)
        if extracted is None:
            return
        p, desc = extracted
        index, dist = self.index.knnSearch(desc, min(10, len(self.xyz)), params={"checks": 76})
        q = self.xyz[index]
        # Several old views can see the same landmark. Use the nearest
        # geographically distinct neighbour for the descriptor ratio test.
        other = np.linalg.norm(q - q[:, :1], axis=2) > 0.08
        second = np.min(np.where(other, dist, 0.9), axis=1)
        ratio = dist[:, 0] / np.maximum(second, 0.00001)
        ok = (ratio < 0.88) & (dist[:, 0] < 0.35) & (abs(p[:, 2] - q[:, 0, 2]) < 0.045)
        return np.column_stack((p[ok, :2], q[ok, 0, :2], ratio[ok]))

    def observe(self, frame):
        matches = self._pairs(frame)
        if matches is None or not len(matches):
            return
        self.history.append((_calibrate(frame), matches))
        all_pairs = np.vstack(
            [np.column_stack((m, np.full(len(m), i))) for i, (_, m) in enumerate(self.history)]
        )
        pairs = all_pairs[np.argsort(all_pairs[:, 4])]
        _, ids = np.unique(np.round(pairs[:, 2:4] / 0.038), axis=0, return_index=True)
        pairs = pairs[np.sort(ids)[:420]]
        if len(pairs) < 7:
            return
        p, q = pairs[:, :2], pairs[:, 2:4]
        proposal = _consensus(p, q)
        if proposal is None:
            return
        prior, mask = proposal
        views, counts = np.unique(pairs[mask, 5].astype(int), return_counts=True)
        selected = views[np.argsort(-counts)[:3]]
        verify = _depth(self.cloud, [self.history[i][0] for i in selected], prior)
        if verify is None:
            return
        pose, usable, residual, rank = verify
        error = np.linalg.norm(p @ _rz(pose[2])[:2, :2].T + pose[:2] - q, axis=1)
        valid = error < 0.025
        inliers = int(valid.sum())
        med = float(1000 * np.median(error[valid])) if inliers else 1e6
        if inliers < 8 or med > 15 or usable < 100 or residual > 2.2 or rank < 2.0:
            return
        return dict(
            xytheta=pose.tolist(),
            inliers=inliers,
            views=int(len(np.unique(pairs[valid, 5]))),
            residual_mm=residual,
            feature_error_mm=med,
            depth_inliers=usable,
            condition_floor=rank,
            confidence=float(
                min(1.0, inliers / 24) * min(1.0, usable / 320) * np.exp(-residual / 8)
            ),
        )
