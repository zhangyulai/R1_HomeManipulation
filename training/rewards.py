"""Velocity, balance, grip stability and safety scores, 50 Hz."""

import math
import mujoco as mj
import numpy as np


def score(env, readings, action_change):
    d, s, cmd = env.d, env.sensor, env.command
    lin, ang, dz, up, q, v, err, feet, pads, collision, rel = readings
    slip = 0.0
    vel = np.empty(6)
    for j, foot in enumerate(s.soles):
        if feet[j]:
            mj.mj_objectVelocity(s.m, d, mj.mjtObj.mjOBJ_SITE, foot, vel, 0)
            slip += float(vel[3:5] @ vel[3:5])
    tip_speed = angular = tilt = 0.0
    dropped = False
    if env.payload or env.carry:
        mj.mj_objectVelocity(s.m, d, mj.mjtObj.mjOBJ_SITE, s.tcp, vel, 0)
        tip_speed = min(2.0, np.linalg.norm(vel[3:] - d.qvel[:3]) * 4)
        angular = min(2.0, np.linalg.norm(vel[:3]) * 0.5)
    if env.carry:
        tilt = math.acos(float(np.clip(d.xmat[s.can, 8], -1.0, 1.0)))
        dropped = np.linalg.norm(rel) > 0.065 or tilt > 0.785
    falling = up < 0.76 or d.qpos[2] < 0.51
    torques = d.ctrl[: s.nleg]
    margin = np.minimum(q - s.lo, s.hi - q)
    hold = np.linalg.norm(cmd[:3]) < 0.06
    terms = dict(
        track_linear=math.exp(-16 * np.sum((lin[:2] - cmd[:2]) ** 2)),
        track_yaw=math.exp(-4 * (ang[2] - cmd[2]) ** 2),
        balance=math.exp(-120 * max(0.0, 1.0 - up)),
        height=math.exp(-950 * dz * dz),
        slip=min(1.0, slip * 75.0),
        collision=collision,
        smooth=action_change @ action_change / s.nleg,
        torque=np.mean((torques / s.tmax) ** 2),
        energy=np.mean(np.abs(torques * v[: s.nleg])) / 18.0,
        joint_limit=np.sum(np.maximum(0.0, 0.035 - margin)) / 0.035,
        stable_stop=float(hold) * math.exp(-6 * np.sum(lin**2) - 0.5 * np.sum(ang**2)),
        arm_tracking=math.exp(-40 * np.mean(err[s.nleg :] ** 2)),
        hand_stability=tip_speed,
        wrist_rotation=angular,
        can_tilt=tilt,
        dropped=dropped,
        falling=falling,
    )
    reason = "fall" if falling else "drop" if dropped else "collision" if collision else None
    return np.asarray([terms[k] for k in env.cfg["weights"]], dtype=np.float32), reason
