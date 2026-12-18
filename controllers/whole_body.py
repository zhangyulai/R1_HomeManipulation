"""Inverse-dynamics PD. Support wrenches below are for torque calculation only."""

import numpy as np
import mujoco as mj


class WholeBody:
    def __init__(self, m):
        self.m = m
        ids = m.actuator_trnid[:, 0]
        self.iq = m.jnt_qposadr[ids]
        self.iv = m.jnt_dofadr[ids]
        self.force = np.zeros(m.nv)
        self.acc = np.zeros(m.nv)
        self.err = np.zeros(m.nv)
        self.si = [m.site(s + "_sole").id for s in ("left", "right")]
        self.bi = [m.site_bodyid[x] for x in self.si]
        self.h = m.site("right_gripper_tcp").id
        self.freq = np.full(m.nv, 0.0)
        self.freq[:6] = [10, 10, 24, 23, 23, 18]
        self.freq[6:18] = 33
        self.freq[self.iv[12:26]] = 46
        self.freq[self.iv[12:14]] = 43
        self.limit = m.actuator_ctrlrange[:26, 1].copy()
        self.zero = np.zeros(3)

    def torque(self, d, q, v, a, weight, load=0.0, residual=None):
        m = self.m
        mj.mj_differentiatePos(m, self.err, 1.0, d.qpos, q)
        if residual is not None:
            self.err[6:18] += residual
        f = self.freq
        self.acc[:36] = a + f[:36] * (f[:36] * self.err[:36] + 1.65 * (v - d.qvel[:36]))
        tau = self.force
        mj.mj_mulM(m, d, tau, self.acc)
        tau += d.qfrc_bias
        tau -= d.qfrc_passive
        if load:
            mj.mj_applyFT(
                m,
                d,
                np.array([0.0, 0.0, 9.81 * load]),
                self.zero,
                d.site_xpos[self.h],
                m.site_bodyid[self.h],
                tau,
            )
        F = tau[:3].copy()
        R = d.xmat[1].reshape(3, 3)
        T = R @ tau[3:6]
        x1, x2 = d.site_xpos[self.si]
        center = weight * x1 + (1.0 - weight) * x2
        x, y, z = center - d.qpos[:3]
        T[0] -= y * F[2] - z * F[1]
        T[1] -= z * F[0] - x * F[2]
        T[2] -= x * F[1] - y * F[0]
        if 1e-5 < weight < 0.99999:
            dx, dy, dz = x1 - x2
            # Resolve the COP along the inter-foot line into vertical load share.
            shift = (dy * T[0] - dx * T[1]) / max(0.01, F[2] * (dx * dx + dy * dy))
            change = min(0.9 * min(weight, 1 - weight), max(-0.9 * min(weight, 1 - weight), shift))
            weight += change
            T[0] -= change * (dy * F[2] - dz * F[1])
            T[1] -= change * (dz * F[0] - dx * F[2])
            T[2] -= change * (dx * F[1] - dy * F[0])
        self.wrench = (F, T)
        for i, w in enumerate([weight, 1 - weight]):
            if w > 1e-8:
                mj.mj_applyFT(m, d, -w * F, -w * T, d.site_xpos[self.si[i]], self.bi[i], tau)
        tau[6:18] += 80 * self.err[6:18] + 3 * (v[6:18] - d.qvel[6:18])
        d.ctrl[:26] = np.clip(tau[self.iv[:26]], -self.limit, self.limit)

    def step(self, d, q, v, a, weight, load=0.0, residual=None):
        mj.mj_step1(self.m, d)
        self.torque(d, q, v, a, weight, load, residual)
        fingers = self.iv[26:]
        d.ctrl[26:] = np.clip(
            (q[self.iq[26:]] - d.qpos[self.iq[26:]]) * 600.0 - d.qvel[fingers] * 9, -30, 30
        )
        mj.mj_step2(self.m, d)
