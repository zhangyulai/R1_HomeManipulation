"""Depth-verified visual relocalization on top of V4 contact / inertial odometry.

The fast path is V4's local ICP. When its prior fails, feature geometry supplies
a new starting pose, which must independently align static depth surfaces. No
robot state, object annotations or renderer extrinsics enter this module.
"""

from dataclasses import replace
import cv2
import numpy as np
from field.localization import Odometry as _Base, _KeyframeMap, _rz


def _features(frame):
    """ORB tracks with metric depth, omitting the robot and foreground movers."""
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    keys, descriptors = cv2.ORB_create(nfeatures=1100, fastThreshold=12).detectAndCompute(
        gray, None
    )
    if descriptors is None:
        return None
    x, y = np.array([k.pt for k in keys]).round().astype(int).T
    depth = frame.depth
    patch = depth[y[:, None] + [0, 0, 0, -1, 1], x[:, None] + [0, -1, 1, 0, 0]]
    ok = (patch.min(1) > 0.90) & (patch.max(1) < 7.0) & (np.ptp(patch, axis=1) < 0.08)
    ids = np.flatnonzero(ok)
    if len(ids) < 10:
        return None
    points = frame.world(y[ids], x[ids])
    high = points[:, 2] > 0.54
    return points[high], descriptors[ids[high]]


def _proposal(current, reference, center):
    """Two-point RANSAC for XY and heading, followed by a rigid inlier fit."""
    if current is None or reference is None or min(len(current[0]), len(reference[0])) < 10:
        return
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(current[1], reference[1], k=2)
    ranked = sorted(
        (a for a, b in pairs if a.distance < 0.78 * b.distance and a.distance < 57),
        key=lambda m: m.distance,
    )
    unique = {}
    for match in ranked:
        unique.setdefault(match.trainIdx, match.queryIdx)
    if len(unique) < 10:
        return
    p = current[0][list(unique.values())]
    q = reference[0][list(unique)]
    ok = abs(p[:, 2] - q[:, 2]) < 0.04
    p = p[ok, :2][:100] - center[:2]
    q = q[ok, :2][:100] - center[:2]
    if len(p) < 10:
        return
    i, j = np.triu_indices(min(36, len(p)), 1)
    v = p[j] - p[i]
    w = q[j] - q[i]
    norm = np.linalg.norm(v, axis=1)
    keep = (norm > 0.34) & (abs(norm - np.linalg.norm(w, axis=1)) < 0.045)
    if not keep.any():
        return
    v, w = v[keep], w[keep]
    angle = np.arctan2(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0], (v * w).sum(axis=1))
    c, s = np.cos(angle), np.sin(angle)
    R = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    a = i[keep]
    delta = q[a] - np.einsum("nij,nj->ni", R, p[a])
    error = p @ R.transpose(0, 2, 1) + delta[:, None, :] - q
    inliers = (error**2).sum(axis=2) < 0.035**2
    mask = inliers[inliers.sum(axis=1).argmax()]
    if mask.sum() < max(10, 0.28 * len(p)):
        return
    p, q = p[mask], q[mask]
    a, b = p.mean(axis=0), q.mean(axis=0)
    if np.linalg.norm(p.std(axis=0)) < 0.22:
        return
    h = (p - a).T @ (q - b)
    yaw = np.arctan2(h[0, 1] - h[1, 0], h.trace())
    xy = b - _rz(yaw)[:2, :2] @ a
    if np.linalg.norm(xy) > 0.8 or abs(yaw) > 0.45:
        return
    return np.r_[xy, yaw], len(p)


def _adjust(frame, center, delta):
    R = _rz(delta[2])
    return replace(
        frame,
        origin=center + R @ (frame.origin - center) + [delta[0], delta[1], 0.0],
        rotation=R @ frame.rotation,
    )


class _Map(_KeyframeMap):
    def __init__(self):
        super().__init__()
        self.features = {}
        self.bad = {}
        self.confirmed = self.contradicted = self.obscured = 0
        self.relocalizations = []
        self.probes = self.rejected = self.retired = self.revisits = self.invalid = 0

    def insert(self, odo, f):
        super().insert(odo, f)
        if self.keys and self.keys[-1][0] == odo.time:
            self.features[odo.time] = _features(f)
            self.bad[odo.time] = np.zeros(len(self.keys[-1][-1]), np.int8)
            active = {k[0] for k in self.keys}
            for t in set(self.features) - active:
                del self.features[t], self.bad[t]

    def _refresh(self, odo, f):
        # A deeper ray proves previously occupied space is now empty. A
        # shallower ray might merely be occlusion and never removes a point.
        h, w = f.depth.shape
        for idx, (t, dist, origin, direction, pts) in enumerate(self.keys):
            if (
                odo.time - t < 6
                or np.linalg.norm(origin - f.origin) > 1.2
                or direction @ f.rotation[:, 2] < 0.60
            ):
                continue
            p = (pts[:, :3] - f.origin) @ f.rotation
            uv = p @ f.K.T
            u, v = np.floor(uv[:, :2] / np.maximum(p[:, 2:], 0.01)).astype(int).T
            ids = np.flatnonzero((p[:, 2] > 0.9) & (u >= 2) & (u < w - 2) & (v >= 2) & (v < h - 2))
            if len(ids) < 80:
                continue
            z = f.depth[v[ids, None] + [-1, 1, 0, 0, 0], u[ids, None] + [0, 0, -1, 1, 0]]
            score = self.bad[t]
            clear = (z.min(1) > p[ids, 2] + 0.08) & (z.max(1) < 7.0)
            stable = abs(z[:, 4] - p[ids, 2]) < 0.025
            self.confirmed += int(stable.sum())
            self.contradicted += int(clear.sum())
            self.obscured += int(np.count_nonzero(z[:, 4] < p[ids, 2] - 0.08))
            score[ids[stable]] = 0
            score[ids[clear]] = np.minimum(3, score[ids[clear]] + 1)
            keep = score < 3
            self.revisits += 1
            if keep.sum() >= 100 and not keep.all():
                self.retired += int((~keep).sum())
                self.keys[idx] = (t, dist, origin, direction, pts[keep])
                self.bad[t] = score[keep]
                # Remove feature anchors in the same cleared patches, but
                # preserve nearby descriptors at different depths.
                if self.features[t] is not None:
                    from scipy.spatial import cKDTree

                    xyz, desc = self.features[t]
                    nearest, _ = cKDTree(pts[~keep, :3]).query(xyz, distance_upper_bound=0.045)
                    safe = ~np.isfinite(nearest)
                    self.features[t] = (xyz[safe], desc[safe])

    def _recover(self, odo, f):
        self.probes += 1
        current = _features(f)
        candidates = []
        for item in self.keys:
            t, _, origin, view, cloud = item
            if np.linalg.norm(origin - f.origin) > 2.3 or view @ f.rotation[:, 2] < 0.42:
                continue
            fit = _proposal(current, self.features[t], odo.position)
            if fit is not None:
                candidates.append((fit[1], fit[0], item))
        for n, prior, item in sorted(candidates, key=lambda a: -a[0])[:3]:
            ref, dist, _, _, points = item
            proposal = _adjust(f, odo.position, prior)
            check = self._solve(points, proposal, odo.position, True)
            if check is None:
                continue
            refine, usable, quality = check
            if usable < 110 or quality > 0.0018:
                continue
            delta = np.r_[_rz(refine[2])[:2, :2] @ prior[:2] + refine[:2], prior[2] + refine[2]]
            if np.linalg.norm(delta[:2]) < 0.006 and abs(delta[2]) < 0.003:
                continue
            loop = bool(odo.path - dist > 0.7 and odo.time - ref > 6.0)
            self.accepted += 1
            self.closures += int(loop)
            self.corrected += abs(delta)
            row = dict(
                time_s=round(odo.time, 3),
                reference_s=round(ref, 3),
                loop=loop,
                inliers=usable,
                orb_inliers=n,
                gain=1.0,
                residual_mm=round(quality * 1000, 4),
                applied_xy_mm_yaw_mrad=np.round(delta * 1000, 4).tolist(),
            )
            self.matches.append(row)
            self.relocalizations.append(row)
            return delta, False
        self.rejected += 1

    def register(self, odo, f):
        depth = f.depth[::12, ::12]
        if np.count_nonzero((depth > 0.2) & np.isfinite(depth)) < 0.10 * depth.size:
            self.invalid += 1
            return
        prior = self.accepted
        attempts = self.attempts
        match = super().register(odo, f)
        if match is None or not self.keys:
            return match
        if self.accepted > prior:
            self._refresh(odo, _adjust(f, odo.position, match[0]))
        elif self.attempts > attempts:
            recovery = self._recover(odo, f)
            if recovery is not None:
                return recovery
        return match

    def report(self):
        return dict(
            **super().report(),
            relocalizations=self.relocalizations,
            relocalization_attempts=self.probes,
            rejected_proposals=self.rejected,
            map_revisits=self.revisits,
            invalid_frames=self.invalid,
            confirmed_depth_rays=self.confirmed,
            contradicted_depth_rays=self.contradicted,
            occluded_depth_rays=self.obscured,
            stale_surfels_removed=self.retired
        )


class Odometry(_Base):
    """Drop-in V4.1 filter. Inputs and pose conventions are unchanged."""

    def __init__(self, m, initial):
        super().__init__(m, initial)
        self.map = _Map()
