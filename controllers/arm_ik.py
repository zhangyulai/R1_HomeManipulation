"""Named 5-axis DLS with a free yaw. Solve the can centre on the approach ray."""

import numpy as np
import mujoco as mj
from controllers.locomotion import REST, H, stance, rot, batch_legs, blend

MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0])
# A symmetric observation pose. Both cameras see their own fingers and the tabletop.
INSPECT_LEFT = np.array([0.085, 0.45, -0.17, -0.49, -0.62])


class Arm:
    def __init__(self, m, side="right"):
        self.m = m
        self.d = mj.MjData(m)
        self.iq = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.side = side
        block = {"left": slice(14, 19), "right": slice(19, 24)}[side]
        self.axes = self.iq[block]
        self.other = self.iq[19:24] if side == "left" else self.iq[14:19]
        self.iv = m.jnt_dofadr[m.actuator_trnid[block, 0]]
        self.site = m.site(side + "_gripper_tcp").id
        self.jp = np.zeros((3, m.nv))
        self.jr = self.jp.copy()
        self.lo, self.hi = m.jnt_range[m.actuator_trnid[block, 0]].T

    def stand(self, goal, x=-0.043, y=0.0, height=H):
        yaw = goal[2]
        q = self.m.qpos0.copy()
        q[:2] = goal[:2] + rot(yaw) @ [x, y]
        q[2] = height
        q[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        q[7:19] = batch_legs(self.m, q[None, :3], np.array([yaw]), stance(goal)[None])[0]
        q[self.iq[12:26]] = REST
        q[self.iq[26:]] = 0.019
        return q

    def inspect(self, goal, x=-0.066):
        q = self.stand(goal, x=x)
        q[self.iq[14:19]] = INSPECT_LEFT
        q[self.iq[19:24]] = MIRROR * INSPECT_LEFT
        return q

    def solve(self, q, xyz, offset=0.0, pitch=0.0, seed=None):
        m = self.m
        d = self.d
        d.qpos[:] = q
        x = np.array([-0.65, -0.55, 0.24, 0.54, 0.6]) if seed is None else seed.copy()
        if self.side == "left" and seed is None:
            x *= MIRROR
        axes = self.axes
        for it in range(35):
            d.qpos[axes] = x
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            b = m.site_bodyid[self.site]
            R = d.xmat[b].reshape(3, 3)
            p = d.xpos[b] + R @ m.site_pos[self.site]
            tip = p + offset * R[:, 0]
            error = np.r_[xyz - tip, 0.20 * (pitch - R[2, 0]), -0.23 * R[2, 1]]
            if np.max(np.abs(error)) < 0.000008:
                break
            mj.mj_jac(m, d, self.jp, self.jr, tip, b)
            W = self.jr[:, self.iv]
            J = np.vstack(
                [
                    self.jp[:, self.iv],
                    0.20 * (W[0] * R[1, 0] - W[1] * R[0, 0]),
                    0.23 * (W[0] * R[1, 1] - W[1] * R[0, 1]),
                ]
            )
            dx = J.T @ np.linalg.solve(J @ J.T + np.eye(5) * 0.000009, error)
            x = np.clip(
                x + dx / max(1.0, np.max(np.abs(dx)) / 0.21), self.lo + 0.018, self.hi - 0.018
            )
        if np.linalg.norm(error[:3]) > 0.0008:
            raise ValueError(f"unreachable {xyz}, residual {error}")
        result = q.copy()
        result[axes] = x
        return result

    def path(self, q, targets):
        for point, offset, pitch in targets:
            q = self.solve(q, point, offset, pitch, q[self.axes])
            yield q
