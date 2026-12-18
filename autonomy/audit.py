"""Independent V3 dynamics check from reset state and motor commands alone."""

from copy import copy
from hashlib import sha256

import mujoco as mj
import numpy as np


def _validate(m):
    free = [
        m.body(m.jnt_bodyid[j]).name
        for j in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    ]
    joints = m.actuator_trnid[:, 0]
    passive = sorted(set(range(m.njnt)) - set(joints))
    rails = {
        m.joint(j).name: m.body(m.jnt_bodyid[j]).name
        for j in passive
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE
    }
    if (
        set(free) != {"pelvis", "can", "bottle", "cup", "apple", "box"}
        or rails
        not in ({"sweep": "courier"}, {"sweep": "courier", "drawer": "moving_counter"})
        or len(passive) != len(free) + len(rails)
        or m.nu != 30
        or len(set(joints)) != m.nu
        or not np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
        or not np.all(m.jnt_limited[joints] & m.actuator_ctrllimited)
        or not np.all(m.actuator_gear[:, 0] == 1)
        or not np.all(m.actuator_gainprm[:, 0] == 1)
        or m.na
        or m.neq
        or m.ntendon
        or m.nmocap
        or m.nplugin
        or np.any(m.body_gravcomp)
        or m.opt.disableflags
        or not np.array_equal(m.opt.gravity, [0, 0, -9.81])
        or m.opt.timestep != 0.002
        or any(
            callback()
            for callback in (
                mj.get_mjcb_control,
                mj.get_mjcb_passive,
                mj.get_mjcb_contactfilter,
                mj.get_mjcb_act_gain,
                mj.get_mjcb_act_bias,
                mj.get_mjcb_act_dyn,
            )
        )
    ):
        raise ValueError(
            "Unexpected V3 constraints, actuators, free bodies or dynamics"
        )
    return free, list(rails)


class Auditor:
    """Attach after scene.initialize and before the first physics step.

    The original contact observer remains active. The replay never feeds the robot
    or the planner. Its success describes physics consistency, not task completion.
    """

    def __init__(self, r):
        if r.d.time != 0 or r.steps != 0:
            raise ValueError("Attach the auditor immediately after reset")
        self.free, self.rails = _validate(r.m)
        self.robot = r
        # Freeze the compiled scene, including contact parameters and rail dynamics.
        m = self.model = copy(r.m)
        d = self.shadow = mj.MjData(m)
        d.qpos[:] = r.d.qpos
        d.qvel[:] = r.d.qvel
        mj.mj_forward(m, d)
        self.initial_rails = {
            k: [float(d.joint(k).qpos[0]), float(d.joint(k).qvel[0])]
            for k in self.rails
        }
        self.initial_hash = sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()
        self.controls = sha256()
        joints = m.actuator_trnid[:, 0]
        self.iq = m.jnt_qposadr[joints]
        self.iv = m.jnt_dofadr[joints]
        self.passive = np.setdiff1d(np.arange(m.nv), self.iv)
        self.low, self.high = m.jnt_range[joints].T
        self.speed = np.zeros(m.nu)
        self.torque = np.zeros(m.nu)
        self.excess = np.zeros(m.nu)
        self.errors = np.zeros(7)
        self.steps = 0
        self.result = None
        self.previous = r.observer
        self.hook = self._step
        r.observer = self.hook

    def _compare(self, d):
        ref = self.shadow
        now = [
            abs(d.qpos - ref.qpos).max(),
            abs(d.qvel - ref.qvel).max(),
            abs(d.time - ref.time),
            abs(d.qfrc_actuator[self.passive]).max(),
            abs(d.qfrc_applied).max(),
            abs(d.xfrc_applied).max(),
            np.maximum(
                d.ctrl - self.model.actuator_ctrlrange[:, 1],
                self.model.actuator_ctrlrange[:, 0] - d.ctrl,
            ).max(),
        ]
        np.maximum(self.errors, now, out=self.errors)
        q = d.qpos[self.iq]
        np.maximum(
            self.excess, np.maximum(q - self.high, self.low - q), out=self.excess
        )
        np.maximum(self.speed, abs(d.qvel[self.iv]), out=self.speed)
        np.maximum(self.torque, abs(d.qfrc_actuator[self.iv]), out=self.torque)

    def _step(self, m, d):
        if self.previous is not None:
            self.previous(m, d)
        self._compare(d)
        self.controls.update(d.ctrl.tobytes())
        self.shadow.ctrl[:] = d.ctrl
        mj.mj_step(self.model, self.shadow)
        self.steps += 1
        # Robot.tick refreshes forward dynamics after ten split steps (50 Hz).
        if self.steps % 10 == 0:
            mj.mj_forward(self.model, self.shadow)

    def finish(self):
        """Detach, check the final state as well, and return a JSON-ready report."""
        if self.result is not None:
            return self.result
        r = self.robot
        attached = r.observer is self.hook
        if attached:
            r.observer = self.previous
        self.hook = None
        self._compare(r.d)
        warnings = [int(d.warning.number.sum()) for d in (r.d, self.shadow)]
        reasons = []
        if not attached or self.steps == 0 or self.steps != r.steps:
            reasons.append("incomplete observer coverage")
        if any(warnings):
            reasons.append("MuJoCo warnings")
        if not np.all(self.errors[:3] < 1e-12):
            reasons.append("state or clock mismatch")
        if not np.all(self.errors[3:6] == 0):
            reasons.append("external or unactuated force")
        if not self.errors[6] < 1e-12 or not np.all(self.excess < 1e-5):
            reasons.append("control or joint limit exceeded")
        if not np.all(np.isfinite(self.torque)):
            reasons.append("nonfinite actuator force")

        def number(x):
            return float(x) if np.isfinite(x) else None

        self.result = dict(
            success=not reasons,
            reason=", ".join(reasons) or "matched",
            steps=self.steps,
            live_steps=int(r.steps),
            duration_s=number(r.d.time),
            mj_version=mj.__version__,
            timestep_s=self.model.opt.timestep,
            gravity=self.model.opt.gravity.tolist(),
            free_bodies=self.free,
            initial_rail_position_velocity=self.initial_rails,
            initial_state_sha256=self.initial_hash,
            controls_sha256=self.controls.hexdigest(),
            live_warnings=warnings[0],
            replay_warnings=warnings[1],
            max_qpos_error=number(self.errors[0]),
            max_qvel_error=number(self.errors[1]),
            max_clock_error=number(self.errors[2]),
            max_unactuated_force=number(self.errors[3]),
            max_qfrc_applied=number(self.errors[4]),
            max_xfrc_applied=number(self.errors[5]),
            max_control_excess=number(self.errors[6]),
            max_joint_excess=list(map(number, self.excess)),
            peak_torques_and_forces=list(map(number, self.torque)),
            peak_joint_speeds=list(map(number, self.speed)),
            actuator_order=[self.model.actuator(i).name for i in range(self.model.nu)],
        )
        # Release the independent scene immediately when running many audited trials.
        self.shadow = self.model = None
        return self.result
