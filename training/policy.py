"""Shared proprioception and bounded leg-position residuals at 50 Hz.

Deployment uses the two right finger pads and wrist orientation for the payload.
The original PPO training observations retain the simulated can pose. Network
arrays are read without unpickling.
"""

from pathlib import Path
import json
import os
import numpy as np
import mujoco as mj
import yaml

ROOT = Path("/home/zyl/EmbodiedProjects/R1_HomeManipulation")
if ROOT != Path.cwd().resolve() or Path(__file__).resolve().parent != ROOT / "training":
    raise RuntimeError("Run from the verified R1_HomeManipulation directory")


def safe(relative):
    target = ROOT / relative
    if not target.is_relative_to(ROOT) or ".." in target.parts:
        raise ValueError(target)
    p = ROOT
    for name in target.relative_to(ROOT).parts:
        p = p / name
        if p.is_symlink() or p.resolve() != p or (p.is_file() and p.stat().st_nlink != 1):
            raise ValueError(p)
    return target


def config():
    return yaml.safe_load(safe("configs/training.yaml").read_text())


def save_json(path, obj):
    p = safe(path)
    tmp = safe(str(p) + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, p)


class Sense:
    """Observation schema derived from actual motor transmission names and joint addresses."""

    def __init__(self, model, *, estimate_payload=False):
        self.m = m = model
        self.estimate_payload = estimate_payload
        assert m.nu == 30
        ids = m.actuator_trnid[:, 0]
        self.names = [m.joint(i).name for i in ids]
        self.j = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids]
        self.nleg = sum(any(k in n for k in ("hip", "knee", "ankle")) for n in self.names)
        self.nfinger = sum("finger" in n for n in self.names)
        self.nrobot = len(ids) - self.nfinger
        assert self.nleg == 12 and self.nfinger == 4
        assert all(any(k in n for k in ("hip", "knee", "ankle")) for n in self.names[: self.nleg])
        assert all("finger" in n for n in self.names[self.nrobot :])
        self.legs = self.j[: self.nleg]
        self.lo, self.hi = m.jnt_range[ids[: self.nrobot]].T
        self.tmax = m.actuator_ctrlrange[: self.nleg, 1]
        self.base = m.body("pelvis").id
        self.soles = [m.site(n + "_sole").id for n in ("left", "right")]
        self.feet = m.site_bodyid[self.soles]
        self.tcp = m.site("right_gripper_tcp").id
        self.can = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "can")
        self.can_geom = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "can_collision")
        self.floor = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor")
        self.pads = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "right_pad_" + str(i)) for i in (1, 2)]
        if estimate_payload and min(self.pads) < 0:
            raise ValueError("Deployment requires both right finger pads")
        self.mask = np.full(m.ngeom, -1, dtype=int)
        for i, foot in enumerate(self.feet):
            self.mask[m.geom_bodyid == foot] = i
        self.fields = {}
        self.size = 0
        for name, n in [
            ("velocity_local", 3),
            ("angular_velocity_local", 3),
            ("projected_gravity", 3),
            ("command_vx_vy_yaw_height", 4),
            ("height_error", 1),
            ("joint_pos", self.nrobot),
            ("joint_vel", self.nrobot),
            ("joint_reference", self.nrobot),
            ("joint_error", self.nrobot),
            ("finger_widths", self.nfinger),
            ("foot_contact", 2),
            ("right_pads", 2),
            ("carry", 1),
            ("can_up_local", 3),
            ("can_to_tcp_local", 3),
            ("previous_filtered_action", self.nleg),
        ]:
            self.fields[name] = [self.size, self.size + n]
            self.size += n

    def contacts(self, d):
        feet = np.zeros(2)
        pads = np.zeros(2)
        collision = False
        if d.ncon:
            for a, b in d.contact.geom:
                if self.can_geom in (a, b):
                    other = b if a == self.can_geom else a
                    if other in self.pads:
                        pads[self.pads.index(other)] = 1.0
                    continue
                if self.floor in (a, b):
                    i = self.mask[b if self.floor == a else a]
                    if i >= 0:
                        feet[i] = 1.0
                    else:
                        collision = True
                else:
                    collision = True
        return feet, pads, collision

    def read(self, d, cmd, qref, carry, prev):
        q = d.qpos[self.j]
        v = d.qvel[self.v]
        qr = np.asarray(qref)[: self.nrobot]
        command = np.asarray(cmd)
        if qr.shape != (self.nrobot,) or command.shape != (4,):
            raise ValueError("Expected 26 motor references and [vx, vy, yaw_rate, height]")
        R = d.xmat[self.base].reshape(3, 3)
        feet, pads, impact = self.contacts(d)
        up, rel = np.zeros(3), np.zeros(3)
        if carry and self.estimate_payload:
            # Contact loss leaves these slots empty. Never recover by reading the can.
            if pads.all():
                up = R.T @ d.site_xmat[self.tcp].reshape(3, 3)[:, 2]
                center = d.geom_xpos[self.pads].mean(axis=0)
                rel = R.T @ (center - d.site_xpos[self.tcp])
        elif carry and self.can >= 0:
            # Preserve the historical 145-value observation for PPO rollouts.
            up = R.T @ d.xmat[self.can].reshape(3, 3)[:, 2]
            rel = R.T @ (d.xpos[self.can] - d.site_xpos[self.tcp])
        vel = R.T @ d.qvel[:3]
        ang = d.qvel[3:6]
        zerr = d.xpos[self.base, 2] - command[3]
        err = q[: self.nrobot] - qr
        obs = np.concatenate(
            (
                vel * 2.0,
                ang * 0.5,
                -R[2],
                command,
                [zerr * 8],
                q[: self.nrobot],
                v[: self.nrobot] * 0.2,
                qr,
                err * 6,
                q[self.nrobot :] * 24,
                feet,
                pads,
                [float(carry)],
                up,
                rel * 10,
                prev,
            )
        ).astype(np.float32)
        if not np.isfinite(obs).all() or obs.size != self.size:
            raise FloatingPointError("Invalid observation")
        return obs.clip(-5, 5), (
            vel,
            ang,
            zerr,
            R[2, 2],
            q[: self.nrobot],
            v[: self.nrobot],
            err,
            feet,
            pads,
            impact,
            rel,
        )


class Filter:
    def __init__(self, sensor, cfg):
        self.sense = sensor
        self.scale = float(cfg["action_scale"])
        self.alpha = float(cfg["command_filter"])
        self.previous = np.zeros(sensor.nleg, dtype=np.float32)

    def apply(self, a, qref):
        self.previous += self.alpha * (np.clip(a, -1.0, 1.0) - self.previous)
        q = np.asarray(qref, dtype=float)[: self.sense.nleg]
        return (
            np.clip(
                q + self.scale * self.previous, self.sense.lo[: len(q)], self.sense.hi[: len(q)]
            )
            - q
        )


class Residual(Filter):
    """A stateful leg controller. Create one instance per simulation and reset each episode."""

    def __init__(self, m, path="checkpoints/leg_policy.npz"):
        sensor = Sense(m, estimate_payload=True)
        with np.load(safe(path), allow_pickle=False) as f:
            if list(f["names"]) != sensor.names:
                raise ValueError("Different actuator ordering")
            super().__init__(sensor, f)
            self.net = [(f[f"w{i}"], f[f"b{i}"]) for i in range(int(f["layers"]))]
            assert (
                self.net[0][0].shape[1] == sensor.size and self.net[-1][0].shape[0] == sensor.nleg
            )

    def reset(self):
        self.previous.fill(0)

    def mean(self, obs):
        x = obs
        for w, b in self.net[:-1]:
            x = w @ x + b
            x[x < 0] = np.expm1(x[x < 0])
        w, b = self.net[-1]
        return w @ x + b

    def __call__(self, d, cmd, qref, carry=False):
        x, _ = self.sense.read(d, cmd, qref, carry, self.previous)
        return self.apply(self.mean(x), qref)
