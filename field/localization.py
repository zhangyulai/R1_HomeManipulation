"""Contact-aided inertial odometry with a local RGB-D keyframe map.

Only the initial double-support stance calibrates the map. The private FK buffer
is always rooted at the origin and receives the encoder angles and rates. Camera
extrinsics are evaluated in that local frame, including when a wrist moves.
"""

import mujoco as mj
import numpy as np
from vision.detector import Frame


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quat(q):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def _angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _level(up):
    """Map a measured body-frame vertical to +Z, with zero heading."""
    x, y, z = up / np.linalg.norm(up)
    c = np.hypot(y, z)
    return np.array([[c, -x * y / c, -x * z / c], [0.0, z / c, -y / c], [x, y, z]])


def _surface_samples(f):
    """Sparse colored surfels from local least-squares depth planes."""
    h, w = f.depth.shape
    stride = max(5, round(w / 115))
    v, u = np.mgrid[6 : h - 6 : stride, 6 : w - 6 : stride].reshape(2, -1)
    if not len(v):
        return np.empty((0, 9))
    dv, du = np.mgrid[-4:5:4, -4:5:4].reshape(2, 9, 1)
    depths = f.depth[v + dv, u + du].astype(float)
    valid = (depths > 0.92).all(axis=0) & (depths < 7.0).all(axis=0)
    # A planar patch is affine in inverse depth over its image coordinates.
    inv = 1 / np.where(valid, depths, 1.0)
    a = (du * inv).sum(axis=0) / 96.0
    b = (dv * inv).sum(axis=0) / 96.0
    c = inv.mean(axis=0)
    residual = np.max(np.abs(inv - a * du - b * dv - c), axis=0) / (c * c)
    rays = np.column_stack((u + 0.5, v + 0.5, np.ones_like(u))) @ np.linalg.inv(f.K).T
    point = f.origin + (rays @ f.rotation.T) / c[:, None]
    normal = np.column_stack((a, b, c - a * (u + 0.5) - b * (v + 0.5))) @ f.K
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
    normal = normal @ f.rotation.T
    # Low foreground movers and horizontal planes provide unreliable SE(2) anchors.
    good = valid & (residual < 0.004) & (point[:, 2] > 0.54) & (np.abs(normal[:, 2]) < 0.65)
    # Avoid grazing angles and depth edges that can straddle different objects.
    good &= (np.sum((point - f.origin) * normal, axis=1) * c) > 0.40
    return np.column_stack((point[good], normal[good], f.rgb[v[good], u[good]]))


class _KeyframeMap:
    """Projective point-to-plane ICP against bounded, immutable RGB-D keyframes."""

    def __init__(self):
        self.keys = []
        self.accepted = self.attempts = self.closures = 0
        self.last = -np.inf
        self.previous_pose = None
        self.matches = []
        self.corrected = np.zeros(3)

    @staticmethod
    def _solve(cloud, f, center, loop=False):
        xyz, normal, rgb = cloud[:, :3], cloud[:, 3:6], cloud[:, 6:]
        h, w = f.depth.shape
        invK = np.linalg.inv(f.K)
        change = np.zeros(3)
        for _ in range(4):
            rotation = _rz(change[2])
            mat = rotation @ f.rotation
            origin = center + rotation @ (f.origin - center) + [change[0], change[1], 0.0]
            local = (xyz - origin) @ mat
            pix = local @ f.K.T
            u, v = (pix[:, :2] / np.maximum(local[:, 2:], 0.1)).T
            ids = np.flatnonzero(
                (local[:, 2] > 0.92) & (u >= 1) & (v >= 1) & (u < w - 1) & (v < h - 1)
            )
            if ids.size < 90:
                return
            u, v = u[ids].astype(int), v[ids].astype(int)
            z = f.depth[v, u]
            delta_rgb = np.mean(abs(f.rgb[v, u] - rgb[ids]), axis=1)
            valid = (abs(z - local[ids, 2]) < 0.03) & (delta_rgb < 50)
            u, v, z, ids = u[valid], v[valid], z[valid], ids[valid]
            if ids.size < 90:
                return
            rays = np.column_stack((u + 0.5, v + 0.5, np.ones_like(u))) @ invK.T
            p = origin + (rays @ mat.T) * z[:, None]
            n = normal[ids]
            residual = np.einsum("ij,ij->i", p - xyz[ids], n)
            # Cauchy weights attenuate occluders, specular changes and moving props.
            weights = 1 / ((1 + (residual / 0.003) ** 2) * (1 + (delta_rgb[valid] / 25.0) ** 2))
            usable = np.count_nonzero(weights > 0.35)
            if usable < 80:
                return
            arm = p - center
            J = np.column_stack((n[:, :2], arm[:, 0] * n[:, 1] - arm[:, 1] * n[:, 0]))
            normal_eq = (J.T * weights) @ J
            # Regularize weak directions such as translation along a blank wall.
            prior = np.diag([16.0, 16.0, 90.0] if loop else [80.0, 80.0, 430.0])
            step = np.linalg.solve(normal_eq + prior, -J.T @ (residual * weights) - prior @ change)
            change += step
            if np.linalg.norm(change[:2]) > 0.025 or abs(change[2]) > 0.009:
                return
            if np.linalg.norm(step) < 1e-5:
                break
        quality = float(np.median(abs(residual)))
        if quality > 0.0028:
            return
        return change, int(usable), quality

    def register(self, odo, f):
        if odo.time - self.last < 0.4:
            return
        self.last = odo.time
        direction = f.rotation[:, 2]
        if self.previous_pose is not None:
            prev, view = self.previous_pose
            # Repeated exposures from a stationary rig share quantization bias.
            # Do not feed that same constraint to the filter on every frame.
            if np.linalg.norm(prev - f.origin) < 0.035 and view @ direction > 0.997:
                return
        self.previous_pose = (f.origin.copy(), direction.copy())
        ranked = []
        novel = True
        for entry in self.keys:
            t, dist, origin, view, cloud = entry
            gap = np.linalg.norm(origin - f.origin)
            angle = 1 - float(view @ direction)
            if gap < 0.22 and angle < 0.045:
                novel = False
            if gap < 3.4 and angle < 0.95:
                revisit = (
                    gap < 0.90 and angle < 0.32 and odo.path - dist > 0.7 and odo.time - t > 6.0
                )
                ranked.append((gap + 1.2 * angle - 0.45 * revisit, revisit, entry))
        if ranked:
            ranked.sort(key=lambda a: a[0])
            self.attempts += 1
            best = ranked[0]
            # A revisit is anchored to its old keyframe instead of co-moving
            # neighbours, so successful registration can remove accumulated drift.
            pool = ranked[:1] if best[1] else ranked[:3]
            cloud = np.vstack([item[2][4] for item in pool])
            estimate = self._solve(cloud, f, odo.position, best[1])
            if estimate is not None:
                delta, count, residual = estimate
                # Weight short-baseline updates conservatively. A verified
                # revisit supplies a much stronger absolute constraint.
                gain = 1.0 if best[1] else 0.18 / (1.0 + (residual / 0.001) ** 2)
                delta *= gain
                self.accepted += 1
                self.closures += int(best[1])
                self.corrected += np.abs(delta)
                self.matches.append(
                    dict(
                        time_s=round(odo.time, 3),
                        reference_s=round(best[2][0], 3),
                        loop=bool(best[1]),
                        inliers=count,
                        gain=round(gain, 4),
                        residual_mm=round(residual * 1000.0, 4),
                        applied_xy_mm_yaw_mrad=np.round(delta * 1000.0, 4).tolist(),
                    )
                )
                return delta, novel
        return np.zeros(3), novel

    def insert(self, odo, f):
        cloud = _surface_samples(f)
        if len(cloud) < 100:
            return
        self.keys.append((odo.time, odo.path, f.origin.copy(), f.rotation[:, 2].copy(), cloud))
        if len(self.keys) > 48:
            self.keys.pop(0)

    def report(self):
        return dict(
            keyframes=len(self.keys),
            surfels=sum(len(k[-1]) for k in self.keys),
            registration_attempts=self.attempts,
            registrations=self.accepted,
            loop_closures=self.closures,
            absolute_xy_mm_yaw_mrad=(self.corrected * 1000).tolist(),
            matches=self.matches,
        )


class Odometry:
    def __init__(self, m, initial):
        self.m = m
        self.fk = mj.MjData(m)
        self.fk.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.initial = np.array(initial, dtype=float)
        self.yaw = float(self.initial[2])
        self.position = np.r_[self.initial[:2], 0.0]
        self.rotation = _rz(self.yaw)
        self.stance = self.initial.copy()
        self.vel = np.zeros(3)
        self.iq = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.iv = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.feet = [m.geom(s + "_foot").id for s in ("left", "right")]
        self.floor = m.geom("floor").id
        self.soles = [m.site(s + "_sole").id for s in ("left", "right")]
        self.time = None
        self.samples = self.double = self.flight = 0
        self.sensors = {k: m.sensor(k).id for k in ("imu_gyro", "imu_accel")}
        self.mounts = {}
        for k in ("head_camera", "left_wrist_camera", "right_wrist_camera"):
            i = m.camera(k).id
            self.mounts[k] = (
                m.cam_bodyid[i],
                m.cam_pos[i].copy(),
                _quat(m.cam_quat[i]) @ np.diag([1.0, -1.0, -1.0]),
            )
        self.frames = dict.fromkeys(self.mounts, 0)
        self.path = 0.0
        self.map = _KeyframeMap()

    @property
    def pose(self):
        return np.r_[self.position[:2], self.yaw]

    def _encoders(self, d, gyro):
        k, m = self.fk, self.m
        k.qpos[self.iq] = d.qpos[self.iq]
        k.qvel[self.iv] = d.qvel[self.iv]
        k.qvel[3:6] = gyro
        mj.mj_kinematics(m, k)
        mj.mj_comPos(m, k)
        mj.mj_comVel(m, k)
        # Sole sites are fixed offsets in the ankle frames.
        bodies = m.site_bodyid[self.soles]
        mats = k.xmat[bodies].reshape(2, 3, 3)
        self.local_feet = k.xpos[bodies] + np.einsum("ijk,ik->ij", mats, m.site_pos[self.soles])
        return mats, k.cvel[bodies, :3]

    def _refresh(self):
        self.rotation = _rz(self.yaw) @ self.level
        feet = self.position + self.local_feet @ self.rotation.T
        self.stance = np.r_[feet[:, :2].mean(axis=0), self.yaw + np.mean(_angle(self.angles))]

    def update(self, d):
        t = float(d.time)
        if self.time is not None and t == self.time:
            return self.pose
        gyro = d.sensor(self.sensors["imu_gyro"]).data.copy()
        accel = d.sensor(self.sensors["imu_accel"]).data.copy()
        soles, angular = self._encoders(d, gyro)
        contacts = d.contact.geom
        on_floor = contacts[np.any(contacts == self.floor, axis=1)]
        count = np.array([np.count_nonzero(on_floor == g) for g in self.feet])
        self.samples += 1
        self.double += int(np.all(count > 0))
        full = count.max() >= 3
        if self.time is None:
            self.level = np.eye(3)
            self.position = np.r_[self.initial[:2], 0.0] - self.rotation @ self.local_feet.mean(
                axis=0
            )
        else:
            dt = t - self.time
            if not 0.0 < dt <= 0.10:
                raise ValueError("Odometry requires consecutive encoder and IMU samples")
            # Gyro prediction of the gravity direction in the new body frame.
            z = self.level[2]
            up = z + np.cross(z, (gyro + self.gyro) * (0.5 * dt))
            # Flat planted soles provide an inclination observation even while
            # accelerating. Use the accelerometer as a gravity sensor only at rest.
            if full:
                w = count**3
                normal = (w @ soles[:, :, 2]) / w.sum()
                up = 0.35 * up + 0.65 * normal
            inertial = self.rotation @ accel - [0.0, 0.0, 9.81]
            if np.linalg.norm(inertial) < 0.012 and np.linalg.norm(gyro) < 0.012:
                up = 0.985 * up + 0.015 * accel / 9.81
            self.level = _level(up)
        projected = self.level @ soles
        angles = np.arctan2(projected[:, 1, 0], projected[:, 0, 0])
        rates = angular @ self.level[2]
        if self.time is not None:
            contact = np.minimum(self.count, count).astype(float) ** 2
            last = self.position
            if contact.sum():
                w = contact / contact.sum()
                # A planted foot is a near-zero twist constraint. Fuse it with
                # the measured support-foot angular rate (gyro + leg encoders)
                # to account for finite torsional compliance during weight transfer.
                drift = dt * (0.45 * self.rates + 0.55 * rates)
                dyaw = w @ (_angle(self.angles - angles) + 0.60 * drift)
                old_offset = self.rotation @ (w @ self.last_feet)
                self.yaw += float(dyaw)
                self.position = (
                    last + old_offset - _rz(self.yaw) @ self.level @ (w @ self.local_feet)
                )
                self.vel = (self.position - last) / dt
            else:
                self.flight += 1
                self.yaw += float(0.5 * dt * (self.gyro + gyro) @ self.level[2])
                self.position = last + dt * (self.vel + 0.5 * dt * inertial)
                self.vel += dt * inertial
            if full:
                w = (count == count.max()).astype(float)
                self.position[2] = -self.level[2] @ (w @ self.local_feet) / w.sum()
            self.path += float(np.linalg.norm(self.position[:2] - last[:2]))
        # At reset the feet touch the plane exactly. Floating-point rounding
        # can leave one or both collision pairs absent until the first step.
        # The initial stance calibration already fixes both sole anchors.
        if self.time is None:
            count = np.full(2, 4)
        self.gyro, self.count, self.angles, self.rates = gyro, count, angles, rates
        self.time, self.last_feet = t, self.local_feet
        self._refresh()
        return self.pose

    def _frame(self, frame, camera):
        body, offset, orientation = self.mounts[camera]
        R = self.rotation @ self.fk.xmat[body].reshape(3, 3)
        p = self.position + self.rotation @ self.fk.xpos[body] + R @ offset
        return Frame(frame.rgb, frame.depth, frame.K, p, R @ orientation)

    def _depth_sample(self, f):
        # In this EGL renderer the resolved depth of a 4x MSAA pixel is
        # sampled at (3/8, 7/8) from the upper left. Account for this calibrated
        # subpixel displacement during ICP, preserving the supplied RGB intrinsics.
        if self.m.vis.quality.offsamples != 4:
            return f
        K = f.K.astype(float, copy=True)
        K[:2, 2] += [0.125, -0.375]
        return Frame(f.rgb, f.depth, K, f.origin, f.rotation)

    def reframe(self, frame, camera, d):
        if d.time != self.time:
            self.update(d)
        self.frames[camera] += 1
        f = self._frame(frame, camera)
        if camera == "head_camera":
            match = self.map.register(self, self._depth_sample(f))
            if match is not None:
                delta, novel = match
                self.position[:2] += delta[:2]
                self.yaw += delta[2]
                self._refresh()
                f = self._frame(frame, camera)
                if novel:
                    self.map.insert(self, self._depth_sample(f))
        return f

    def report(self):
        return dict(
            samples=self.samples,
            double_support_samples=self.double,
            no_shared_contact_samples=self.flight,
            path_m=self.path,
            frames=self.frames.copy(),
            final_pose=self.pose.tolist(),
            **self.map.report()
        )
