"""Online RGB-D pose graph SLAM in a local, gravity-aligned frame.

The V4.1 front end supplies contact/inertial motion and projective ICP. Only
feature-verified revisits enter the graph as nonlocal constraints. With no
usable pose prior, every archived view participates in metric place recognition.
"""

import json
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from field.localization import _angle, _rz, _surface_samples
from scripts.safety import inside
from v41.localization import Odometry as _FrontEnd, _Map, _adjust, _features, _proposal


def _between(a, b):
    return np.r_[_rz(a[2])[:2, :2].T @ (b[:2] - a[:2]), _angle(b[2] - a[2])]


def _place(features, target, center):
    """Outlier-resistant metric place match without any XY or yaw search window."""
    if features is None or target is None or min(len(features[0]), len(target[0])) < 10:
        return
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(features[1], target[1], k=2)
    best = {}
    for a, b in pairs:
        if a.distance < min(57, 0.78 * b.distance):
            if a.trainIdx not in best or best[a.trainIdx].distance > a.distance:
                best[a.trainIdx] = a
    if len(best) < 10:
        return
    p = features[0][[a.queryIdx for a in best.values()]]
    q = target[0][list(best)]
    good = abs(p[:, 2] - q[:, 2]) < 0.04
    p, q = p[good, :2], q[good, :2]
    if len(p) < 10:
        return
    fit, inliers = cv2.estimateAffinePartial2D(
        p, q, method=cv2.RANSAC, ransacReprojThreshold=0.035, maxIters=500
    )
    if fit is None or abs(np.linalg.norm(fit[0, :2]) - 1) > 0.025:
        return
    mask = inliers.ravel().astype(bool)
    if mask.sum() < max(10, 0.28 * len(p)):
        return
    # Refit as rigid SE(2), discarding the scale of the RANSAC hypothesis.
    p, q = p[mask], q[mask]
    if np.linalg.norm(p.std(axis=0)) < 0.22:
        return
    a, b = p.mean(0), q.mean(0)
    H = (p - a).T @ (q - b)
    yaw = np.arctan2(H[0, 1] - H[1, 0], H.trace())
    xy = b + _rz(yaw)[:2, :2] @ (center[:2] - a) - center[:2]
    return np.r_[xy, yaw], len(p)


class _Graph(_Map):
    def __init__(self):
        super().__init__()
        self.nodes, self.edges, self.optimizations = [], [], []
        self.anchor = {}
        self.lost = False
        self.loaded = 0
        self.retrievals = []

    def insert(self, odo, f):
        cloud = _surface_samples(f)
        if len(cloud) < 100:
            return
        t = odo.time
        self.keys.append((t, odo.path, f.origin.copy(), f.rotation[:, 2].copy(), cloud))
        self.anchor[round(t, 3)] = len(self.nodes) - 1
        self.features[t] = _features(f)
        self.bad[t] = np.zeros(len(cloud), np.int8)

    def _recover(self, odo, f):
        self.probes += 1
        current = _features(f)
        candidates = []
        for item in self.keys:
            fit = _place(current, self.features[item[0]], odo.position)
            if fit is not None:
                candidates.append((fit[1], fit[0], item))
        search = dict(
            time_s=round(odo.time, 3),
            searched=len(self.keys),
            candidates=len(candidates),
            recovered=False,
        )
        self.retrievals.append(search)
        for count, prior, item in sorted(candidates, key=lambda a: -a[0]):
            ref, dist, _, _, points = item
            center = odo.position + np.r_[prior[:2], 0]
            check = self._solve(points, _adjust(f, odo.position, prior), center, True)
            if check is None:
                continue
            refine, usable, quality = check
            if usable < 110 or quality > 0.0018:
                continue
            delta = prior + refine
            if not self.lost and np.linalg.norm(delta[:2]) < 0.006 and abs(delta[2]) < 0.003:
                continue
            self.accepted += 1
            self.corrected += abs(delta)
            loop = bool(odo.path - dist > 0.7 and odo.time - ref > 6.0)
            self.closures += int(loop)
            row = dict(
                time_s=search["time_s"],
                reference_s=round(ref, 3),
                loop=loop,
                inliers=usable,
                orb_inliers=count,
                global_match=True,
                gain=1.0,
                residual_mm=round(quality * 1000, 4),
                applied_xy_mm_yaw_mrad=np.round(1000 * delta, 4).tolist(),
            )
            search.update(recovered=True, reference_s=row["reference_s"])
            self.matches.append(row)
            self.relocalizations.append(row)
            self.lost = False
            self.previous_pose = None
            return delta, False
        self.rejected += 1

    def _linearize(self, poses):
        """Whiten SE(2) factors and eliminate the first node (fixed map gauge)."""
        rows, cols, data, residuals = [], [], [], []
        for i, j, z, kind in self.edges:
            pred = _between(poses[i], poses[j])
            e = pred - z
            e[2] = _angle(e[2])
            c, s = np.cos(poses[i, 2]), np.sin(poses[i, 2])
            J = np.array(
                [[-c, -s, pred[1], c, s, 0], [s, -c, -pred[0], -s, c, 0], [0, 0, -1, 0, 0, 1]]
            )
            # Encoder/IMU + local visual motion, versus precise direct depth alignment.
            sigma = (
                np.array([0.001, 0.001, 0.0005])
                if kind == "motion"
                else np.array([0.00025, 0.00025, 0.00012])
            )
            rows.extend(np.repeat(np.arange(3) + len(residuals), 6))
            cols.extend(np.tile([3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2], 3))
            data.extend((J / sigma[:, None]).ravel())
            residuals.extend(e / sigma)
        A = coo_matrix((data, (rows, cols)), shape=(len(residuals), 3 * len(poses))).tocsr()
        return A[:, 3:], np.asarray(residuals)

    def _optimize(self, t):
        old = np.array(self.nodes)
        pose = old.copy()
        A, r = self._linearize(pose)
        start = float(r @ r)
        for _ in range(5):
            step = spsolve((A.T @ A).tocsc(), -A.T @ r)
            if not np.isfinite(step).all():
                return False
            pose[1:] += step.reshape(-1, 3)
            A, r = self._linearize(pose)
            if np.linalg.norm(step, np.inf) < 1e-8:
                break
        end = float(r @ r)
        shift = np.linalg.norm((pose - old)[:, :2], axis=1)
        if end > start + 1e-10 or shift.max() > 0.03 or np.max(abs(pose[:, 2] - old[:, 2])) > 0.015:
            return False
        # Rebase all map quantities consumed by subsequent ICP and place recognition.
        changed = 0
        for k, (stamp, path, origin, view, cloud) in enumerate(self.keys):
            i = self.anchor[round(stamp, 3)]
            a, b = old[i], pose[i]
            if np.linalg.norm(b - a) < 1e-11:
                continue
            R = _rz(b[2] - a[2])
            offset = np.r_[b[:2], 0] - R @ np.r_[a[:2], 0]
            cloud[:, :3] = cloud[:, :3] @ R.T + offset
            cloud[:, 3:6] = cloud[:, 3:6] @ R.T
            if self.features[stamp] is not None:
                xyz, descriptor = self.features[stamp]
                self.features[stamp] = (xyz @ R.T + offset, descriptor)
            self.keys[k] = (stamp, path, R @ origin + offset, R @ view, cloud)
            changed += len(cloud)
        self.nodes = list(pose)
        self.optimizations.append(
            dict(
                time_s=round(t, 3),
                nodes=len(pose),
                before=start,
                after=end,
                max_shift_mm=float(shift.max() * 1000),
                updated_points=changed,
            )
        )
        return True

    def register(self, odo, f):
        depth = f.depth[::12, ::12]
        if np.count_nonzero((depth > 0.2) & np.isfinite(depth)) < 0.1 * depth.size:
            self.invalid += 1
            self.lost = bool(self.keys)
            return
        previous = self.accepted
        if self.lost:
            self.attempts += 1
            result = self._recover(odo, f)
        else:
            result = super().register(odo, f)
        if result is None:
            return
        delta, novel = result
        raw = odo.pose
        post = raw + delta
        i = len(self.nodes)
        row = self.matches[-1] if self.accepted > previous else {}
        ref = row.get("reference_s")
        j = self.anchor.get(ref)
        recovered = row.get("global_match", False)
        verified = False
        if row.get("loop") and not recovered and j is not None and i - j >= 3:
            # ICP supports tracking. A graph loop requires independent RGB matches
            # with metric 3D consensus, enough parallax and agreement with depth.
            item = next(k for k in self.keys if round(k[0], 3) == ref)
            fit = _proposal(_features(f), self.features[item[0]], odo.position)
            if fit is not None:
                diff = fit[0] - delta
                verified = bool(
                    np.linalg.norm(diff[:2]) < 0.035
                    and abs(diff[2]) < 0.015
                    and row["inliers"] >= 110
                    and row["residual_mm"] < 1.8
                )
                row["orb_inliers"] = fit[1]
        if novel or verified or recovered:
            self.nodes.append(post.copy())
            if recovered:
                # The failed prior is not a valid inter-session odometry factor.
                self.edges.append((j, i, _between(self.nodes[j], post), "relocalize"))
            elif i:
                self.edges.append(
                    (i - 1, i, _between(self.nodes[i - 1], raw if verified else post), "motion")
                )
            if verified:
                self.edges.append((j, i, _between(self.nodes[j], post), "loop"))
                if self._optimize(odo.time):
                    delta = self.nodes[-1] - raw
                    self.corrected += abs(delta) - abs(result[0])
                    row["graph_loop"] = [j, i]
                    row["applied_xy_mm_yaw_mrad"] = np.round(delta * 1000, 4).tolist()
                else:
                    self.edges.pop()
                    self.edges[-1] = (i - 1, i, _between(self.nodes[i - 1], post), "motion")
        return delta, novel

    def report(self):
        report = super().report()
        report.update(
            graph_nodes=len(self.nodes),
            graph_edges=len(self.edges),
            verified_loops=sum(e[3] == "loop" for e in self.edges),
            optimizations=len(self.optimizations),
            graph_history=self.optimizations,
            global_searches=self.probes,
            global_relocalizations=len(self.relocalizations),
            searches=self.retrievals,
            tracking=not self.lost,
            loaded_keyframes=self.loaded,
            map_points=report["surfels"],
        )
        return report


class Odometry(_FrontEnd):
    """Sensor-only local SLAM. The reset stance defines the map origin by default."""

    def __init__(self, m, initial=(0.0, 0.0, 0.0)):
        super().__init__(m, initial)
        self.map = _Graph()

    def mark_lost(self):
        """Require a globally verified RGB-D fix before resuming mapping."""
        self.map.lost = bool(self.map.keys)

    def pointcloud(self):
        """Return the optimized sparse XYZ (metres), RGB (0..255) surface samples."""
        if not self.map.keys:
            return np.empty((0, 6))
        return np.vstack([k[-1][:, [0, 1, 2, 6, 7, 8]] for k in self.map.keys])

    def save(self, path):
        """Atomically save a numeric NPZ with poses, factors, surfels and ORB tracks."""
        g = self.map
        if not g.keys:
            raise ValueError("Atlas has no RGB-D keyframes")
        path = inside(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(nodes=np.array(g.nodes))
        entries = []
        for i, (t, dist, origin, view, cloud) in enumerate(g.keys):
            entries.append([t, dist, origin.tolist(), view.tolist(), g.anchor[round(t, 3)]])
            arrays[f"cloud{i}"] = cloud
            arrays[f"bad{i}"] = g.bad[t]
            if g.features[t] is not None:
                arrays[f"xyz{i}"], arrays[f"orb{i}"] = g.features[t]
        edges = [[i, j, z.tolist(), kind] for i, j, z, kind in g.edges]
        arrays["metadata"] = json.dumps(dict(version=1, entries=entries, edges=edges))
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            try:
                np.savez_compressed(temp, **arrays)
                temp.close()
                inside(temp.name).replace(path)
            finally:
                inside(temp.name).unlink(missing_ok=True)
        return path

    def load(self, path):
        """Replace the atlas and request a global fix from the next head exposure."""
        g = _Graph()
        with np.load(inside(path), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if metadata["version"] != 1 or not metadata["entries"]:
                raise ValueError("Incompatible or empty RGB-D atlas")
            g.nodes = list(data["nodes"])
            g.edges = [(i, j, np.asarray(z), kind) for i, j, z, kind in metadata["edges"]]
            # Stamp the old session strictly before t=0, preserving all time gaps.
            end_t, end_path = metadata["entries"][-1][:2]
            for i, (stamp, dist, origin, view, anchor) in enumerate(metadata["entries"]):
                t = stamp - end_t - 10.0
                cloud = data[f"cloud{i}"]
                g.keys.append((t, dist - end_path - 1.0, np.array(origin), np.array(view), cloud))
                g.anchor[round(t, 3)] = anchor
                g.bad[t] = data[f"bad{i}"]
                g.features[t] = (data[f"xyz{i}"], data[f"orb{i}"]) if f"xyz{i}" in data else None
        g.loaded = len(g.keys)
        g.lost = True
        self.map = g
        return self
