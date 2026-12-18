"""Independent width servos with a bounded force command per finger."""

import numpy as np
import mujoco as mj
import yaml
from scripts.safety import inside

CFG = yaml.safe_load(inside("configs/gripper.yaml").read_text())


class Grippers:
    def __init__(self, m, d):
        self.m = m
        self.d = d
        ix = m.actuator_trnid[26:, 0]
        self.iq = m.jnt_qposadr[ix]
        self.iv = m.jnt_dofadr[ix]
        self.channels = {"left": slice(0, 2), "right": slice(2, 4)}
        self.target = np.full(4, CFG["rest"] / 2)
        self.effort = np.full(4, CFG["force"])
        self.grasp_limits = (0.059, 0.072)
        self.pad = {s: [m.geom(s + "_pad_" + k).id for k in ("1", "2")] for s in self.channels}
        self.can = (
            m.geom("can_collision").id
            if mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "can_collision") >= 0
            else None
        )

    def open_gripper(self, side):
        self.set_gripper_width(side, CFG["open"])

    def close_gripper(self, side):
        self.set_gripper_width(side, 0.0)

    def set_gripper_width(self, side, width):
        self.target[self.channels[side]] = np.clip(width, 0.0, CFG["max_width"]) * 0.5

    def set_gripper_force(self, side, force):
        self.effort[self.channels[side]] = np.clip(force, 0.0, CFG["max_force"])

    def get_gripper_width(self, side):
        return float(self.d.qpos[self.iq[self.channels[side]]].sum())

    def get_gripper_contact(self, side):
        pads = self.pad[side]
        values = np.zeros(2)
        wrench = np.zeros(6)
        for i, c in enumerate(self.d.contact):
            if self.can is not None and c.geom1 != self.can and c.geom2 != self.can:
                continue
            for j, g in enumerate(pads):
                if c.geom1 == g or c.geom2 == g:
                    mj.mj_contactForce(self.m, self.d, i, wrench)
                    values[j] += max(0.0, wrench[0])
        return values

    def get_grasp_status(self, side):
        return bool(
            min(self.get_gripper_contact(side)) > CFG["contact_threshold"]
            and self.grasp_limits[0] < self.get_gripper_width(side) < self.grasp_limits[1]
        )

    def drive(self):
        dt = self.target - self.d.qpos[self.iq]
        p = np.maximum(CFG["kp"] * dt, -self.effort)
        self.d.ctrl[26:] = np.clip(p - CFG["kd"] * self.d.qvel[self.iv], -30.0, 30.0)
