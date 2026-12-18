"""Preview footstep generation, leg IK and full-body zero moment tracking."""

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
import yaml
from scripts.safety import inside

GAIT = yaml.safe_load(inside("configs/locomotion.yaml").read_text())
DT = GAIT["dt"]
H = GAIT["pelvis_height"]
HALF = GAIT["half_stance"]
if DT != 0.02:
    raise ValueError("Policy and sensor rate must be 50 Hz")
REST = np.array(
    [0.0, 0.0, -0.04, 0.245, -0.15, 0.81, 0.0, -0.04, -0.245, 0.15, 0.81, 0.0, 0.19, 0.0]
)


def blend(t):
    x = np.clip(t, 0.0, 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def stance(goal):
    return np.array([[*(goal[:2] + rot(goal[2]) @ [0, s * HALF]), 0.0, goal[2]] for s in (1, -1)])


def steps(
    start, end, step=GAIT["step_length"], ang=GAIT["yaw_step"], half=GAIT["step_duration"], first=0
):
    start, end = map(np.asarray, (start, end))
    dist = np.linalg.norm(end[:2] - start[:2])
    n = max(1, int(np.ceil(max(dist / step, abs(end[2] - start[2]) / ang))))
    l = int(round(half / DT))
    ds = GAIT["double_support_frames"]
    pad = GAIT["settle_frames"]
    total = 2 * pad + l * (n + 1) + ds
    ft = np.tile(stance(start), (total, 1, 1))
    weight = np.full(total, 0.5)
    t = np.arange(total)
    for j in range(n + 1):
        swing = (j + first) % 2
        a = pad + j * l
        p0 = ft[a, swing].copy()
        target = start + (end - start) * min(1.0, (j + 1) / n)
        p1 = stance(target)[swing]
        s = np.clip((t - a - ds) / (l - ds), 0.0, 1.0)
        ft[:, swing] += blend(s)[:, None] * (p1 - p0)
        ft[:, swing, 2] += GAIT["step_height"] * np.sin(np.pi * s) ** 2
        w = swing
        weight += (w - (0.5 if j == 0 else 1 - w)) * blend((t - a) / ds)
    weight += (0.5 - w) * blend((t - a - l) / ds)
    yaw = gaussian_filter1d(ft[:, :, 3].mean(axis=1), 5)
    return ft, weight, yaw


def batch_legs(m, base, yaw, feet, seed=None, iters=6):
    n = len(yaw)
    legs = np.arange(2, 14).reshape(2, 6)
    idx = legs.ravel()
    if seed is None:
        q = np.tile(np.array([-0.40, 0.0, 0.0, 0.76, -0.355, 0.0]), (n * 2, 1))
    else:
        q = seed.reshape(n * 2, 6).copy()
    bpos = m.body_pos[idx].reshape(2, 6, 3)
    bmat = Rotation.from_quat(m.body_quat[idx][:, [1, 2, 3, 0]]).as_matrix().reshape(2, 6, 3, 3)
    axes = m.jnt_axis[m.body_jntadr[idx]].reshape(2, 6, 3)
    local = np.stack([m.site(s + "_sole").pos for s in ["left", "right"]])
    root = Rotation.from_rotvec(np.c_[np.zeros((n, 2)), yaw]).as_matrix()
    target = feet.reshape(n * 2, 4)
    last = Rotation.from_rotvec(np.c_[np.zeros((n * 2, 2)), target[:, 3]]).as_matrix()
    for _ in range(iters):
        orient = np.repeat(root, 2, axis=0)
        origin = np.repeat(base, 2, axis=0)
        X = np.empty((n * 2, 6, 3))
        A = np.empty_like(X)
        rotvec = q.reshape(n, 2, 6, 1) * axes
        joint_rot = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(n * 2, 6, 3, 3)
        for j in range(6):
            origin = origin + np.einsum(
                "nsij,sj->nsi", orient.reshape(n, 2, 3, 3), bpos[:, j]
            ).reshape(-1, 3)
            orient = (orient.reshape(n, 2, 3, 3) @ bmat[:, j]).reshape(n * 2, 3, 3)
            X[:, j] = origin
            A[:, j] = np.einsum("nsij,sj->nsi", orient.reshape(n, 2, 3, 3), axes[:, j]).reshape(
                -1, 3
            )
            orient = orient @ joint_rot[:, j]
        out = origin + np.einsum("nsij,sj->nsi", orient.reshape(n, 2, 3, 3), local).reshape(-1, 3)
        error = np.c_[
            target[:, :3] - out, Rotation.from_matrix(last @ orient.transpose(0, 2, 1)).as_rotvec()
        ]
        if np.max(np.abs(error)) < 1e-9:
            break
        J = np.concatenate([np.cross(A, out[:, None] - X), A], axis=2).transpose(0, 2, 1)
        q += np.clip(np.linalg.solve(J, error[..., None])[..., 0], -0.32, 0.32)
    return q.reshape(n, 12)


def smooth_inv(p, h=H):
    n = len(p)
    k = h / 9.81 / (DT * DT)
    M = np.zeros((3, n))
    M[0, 1:] = -k
    M[2, :-1] = -k
    M[1, :] = 1 + 2 * k
    M[1, [0, -1]] -= k
    return solve_banded((1, 1), M, p)


def derivatives(q, yaw):
    a = np.c_[q[:, :3], np.zeros((len(q), 2)), yaw, q[:, 7:37]]
    v = np.gradient(a, DT, axis=0)
    acc = np.gradient(v, DT, axis=0)
    return v, acc


def zmp(m, d, q, v, acc, load, load_side="right"):
    force = np.empty(m.nv)
    cop = np.zeros((len(q), 2))
    for i in range(len(q)):
        d.qpos[:] = q[i]
        d.qvel[:36] = v[i]
        d.qacc[:36] = acc[i]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_rne(m, d, 1, force)
        R = d.xmat[1].reshape(3, 3)
        T = R @ force[3:6]
        fz = force[2] + load * 9.81
        cop[i] = q[i, :2] + ((np.array([-T[1], T[0]]) - q[i, 2] * force[:2]) / fz)
        if load:
            b = m.site(load_side + "_gripper_tcp").bodyid[0]
            hand = d.xpos[b] + d.xmat[b].reshape(3, 3) @ m.site(load_side + "_gripper_tcp").pos
            cop[i] += load * 9.81 * (hand[:2] - q[i, :2]) / fz
    return cop


class Walk:
    def __init__(self, m, start, end, upper=REST, load=0.0, swing=False, load_side="right", **kw):
        ft, self.weight, yaw = steps(start, end, **kw)
        n = len(yaw)
        self.n = n
        self.feet = ft
        self.yaw = yaw
        desired = ft[:, 0, :2] * self.weight[:, None] + ft[:, 1, :2] * (1 - self.weight[:, None])
        base = np.c_[smooth_inv(desired), np.full(n, H)]
        q = np.tile(m.qpos0, (n, 1))
        q[:, 3:7] = np.c_[np.cos(yaw / 2), np.zeros((n, 2)), np.sin(yaw / 2)]
        q[:, m.jnt_qposadr[m.actuator_trnid[12:26, 0]]] = upper
        if swing:
            stride = np.sum((ft[:, 0, :2] - ft[:, 1, :2]) * np.c_[np.cos(yaw), np.sin(yaw)], axis=1)
            wave = gaussian_filter1d(stride, 2.5)
            q[:, m.jnt_qposadr[m.actuator_trnid[14, 0]]] += 0.71 * wave
            if not load:
                q[:, m.jnt_qposadr[m.actuator_trnid[19, 0]]] -= 0.71 * wave
        q[:, m.jnt_qposadr[m.actuator_trnid[26:, 0]]] = 0.036
        d = mj.MjData(m)
        seed = None
        for trial in range(6):
            seed = batch_legs(m, base, yaw, ft, seed, iters=6 if trial == 0 else 4)
            q[:, 7:19] = seed
            q[:, :3] = base
            v, a = derivatives(q, yaw)
            cop = zmp(m, d, q, v, a, load, load_side)
            err = desired - cop
            if np.max(np.abs(err)) < 0.00075:
                break
            base[:, :2] += smooth_inv(err, 0.64) * 1.08
        self.err = err
        self.q = q
        self.v = v
        self.a = a
        self.duration = (n - 1) * DT
        self.command = np.c_[
            np.cos(yaw) * v[:, 0] + np.sin(yaw) * v[:, 1],
            -np.sin(yaw) * v[:, 0] + np.cos(yaw) * v[:, 1],
            v[:, 5],
            q[:, 2],
        ]
        self.command[:, :3] = gaussian_filter1d(self.command[:, :3], 13, axis=0)

    def sample(self, k):
        i = min(int(k), self.n - 2)
        r = min(k - i, 1.0)
        z = 1 - r
        return tuple(arr[i] * z + arr[i + 1] * r for arr in (self.q, self.v, self.a, self.weight))
