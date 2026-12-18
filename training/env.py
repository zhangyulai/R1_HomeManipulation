"""CPU MuJoCo rollouts for the residual walking policy."""

from copy import copy
import math
import numpy as np
import mujoco as mj
import torch
from simulation.scene_builder import model
from controllers.locomotion import Walk, REST
from controllers.whole_body import WholeBody
from training.policy import Sense, Filter, safe
from controllers.gripper import Grippers
from training.rewards import score
from training.mjlab_bridge import Managers, register


def variations(m0, num, seed, level):
    """One independent physical domain per environment. Never modify the shared baseline."""
    result = []
    for i in range(num):
        m = copy(m0)
        r = np.random.default_rng(seed + i + 2100)
        mass = r.uniform(0.975, 1.025)
        claw = r.uniform(0.94, 1.06)
        friction = r.uniform(0.86, 1.1)
        load = r.uniform(0.14, 0.41) if level == 4 and i % 2 == 0 else 0.0
        for j in range(1, m.nbody):
            n = m.body(j).name
            if n == "can":
                continue
            scale = claw if "Dex1" in n else mass
            if n == "right_Dex1_base_link":
                scale += load / m.body_mass[j]
            m.body_mass[j] *= scale
            m.body_inertia[j] *= scale
        m.geom_friction[m.geom("floor").id, 0] = friction
        if level >= 5:
            j = m.body("can").id
            factor = r.uniform(0.965, 1.035)
            m.body_mass[j] *= factor
            m.body_inertia[j] *= factor
        mj.mj_setConst(m, mj.MjData(m))
        result.append(
            (
                m,
                dict(
                    robot_mass_scale=mass,
                    claw_mass_scale=claw,
                    friction=friction,
                    equivalent_right_mass_kg=load,
                    can_mass_kg=float(m.body_mass[m.body("can").id]),
                ),
            )
        )
    return result


class Episode:
    def __init__(self, m, cfg, seed=0, level=2, domain=None):
        self.m = m
        self.cfg = cfg
        self.sensor = Sense(m)
        self.d = mj.MjData(m)
        self.servo = WholeBody(m)
        self.f = Filter(self.sensor, cfg)
        self.domain = domain or {}
        self.payload = self.domain.get("equivalent_right_mass_kg", 0.0)
        self.carry = level >= 5
        self.seed = int(seed)
        self.level = level
        self.round = -1
        self.reset()

    def plan(self, r):
        if self.carry:
            index = 0 if self.level == 5 else 2 if self.level in (6, 7) else int(r.integers(3))
            with np.load(safe("training/carry_reset.npz")) as trace:
                self.q0 = trace["qpos"][index]
                self.v0 = trace["qvel"][index]
            distance = {6: 1.0, 7: 3.0}.get(self.level, 3.52)
            start, end = [
                ([0.0, 0.0, 0.0], [-0.55, 0.0, 0.0]),
                ([-0.55, 0.0, 0.0], [-0.55, 0.0, np.pi / 2]),
                ([-0.55, 0.0, np.pi / 2], [-0.55, distance, np.pi / 2]),
            ][index]
            self.kind = ["carry_back", "carry_turn", "carry_straight"][index]
            return Walk(self.m, start, end, upper=self.q0[self.servo.iq[12:26]], load=0.35)
        # Short movement segments in the clear approach lane, including
        # side steps and a range of arm and body poses.
        start = np.array([-1.18, 0.0, 0.0])
        kind = r.choice(
            ["approach", "forward", "retreat", "turn", "sidestep"], p=[0.20, 0.28, 0.17, 0.20, 0.15]
        )
        if self.level == 1:
            kind = "stand"
        length = r.uniform(0.4, 0.8)
        displacements = {
            "approach": [1.18, 0, 0],
            "forward": [length, 0, 0],
            "retreat": [-0.42, 0, 0],
            "turn": [0, 0, r.choice([-1, 1]) * r.uniform(0.38, 1.2)],
            "sidestep": [0, r.choice([-1, 1]) * 0.22, 0],
            "stand": [0, 0, 0],
        }
        step = 0.060 if kind == "sidestep" else r.uniform(0.11, 0.155)
        upper = REST.copy()
        if self.level >= 3:
            upper[0:2] += r.uniform(-0.035, 0.035, 2)
            upper[2] += r.uniform(-0.14, 0.12)
            upper[12:] += r.uniform(-0.12, 0.08, 2)
            upper[7:12] = [
                r.uniform(-0.18, 0.1),
                r.uniform(-0.29, -0.235),
                0.145,
                r.uniform(-0.46, -0.18),
                r.uniform(-0.1, 0.1),
            ]
        self.kind = str(kind)
        w = Walk(
            self.m,
            start,
            start + np.asarray(displacements[kind]),
            upper=upper,
            step=step,
            half=r.uniform(0.494, 0.534),
            first=int(r.integers(2)),
        )
        if kind == "stand":
            for x in (w.q, w.v, w.a, w.weight, w.command):
                x[:] = x[0]
            w.v.fill(0)
            w.a.fill(0)
            w.command[:, :3] = 0
        return w

    def reset(self):
        self.round += 1
        self.id = self.seed + 10000 * self.round
        self.rng = r = np.random.default_rng(self.id)
        self.walk = self.plan(r)
        self.i = 0
        self.done = False
        self.status = "running"
        self.servo = WholeBody(self.m)
        self.servo.freq[6:18] *= r.uniform(0.988, 1.012)
        self.servo.limit[:12] *= r.uniform(0.965, 1.0)
        self.delay = int(r.integers(2))
        self.previous_cmd = np.zeros(12)
        self.f.previous.fill(0.0)
        d = self.d
        mj.mj_resetData(self.m, d)
        self.grip = Grippers(self.m, d)
        if self.carry:
            # Reset the complete physical state from a previously integrated
            # grasp. After this reset the can can only move via mj_step2.
            d.qpos[:] = self.q0
            d.qvel[:] = self.v0
            self.grip.set_gripper_width("right", 0.024)
        else:
            d.qpos[:] = self.walk.q[0]
        self.grip.set_gripper_width("left", 0.038)
        d.qpos[7:19] += r.normal(scale=0.0006, size=12)
        d.qvel[:3] += r.normal(scale=0.008, size=3)
        mj.mj_forward(self.m, d)
        self.origin = d.qpos[:3].copy()
        self.max_pose = 0.0
        self.max_slip = 0.0
        self.max_tilt = 0.0
        self.min_force = float("inf")
        if self.carry:
            self.offset = d.xpos[self.sensor.can] - d.site_xpos[self.sensor.tcp]
        self.total = 0.0
        self.rms = 0.0
        self.observe()

    def observe(self):
        self.command = self.walk.command[self.i]
        self.ref = self.walk.q[self.i, self.servo.iq[:26]]
        self.obs, self.x = self.sensor.read(
            self.d, self.command, self.ref, self.carry, self.f.previous
        )

    def step(self, a):
        if self.done:
            raise RuntimeError("Ended episode requires reset")
        prev = self.f.previous.copy()
        req = self.f.apply(a, self.ref)
        self.rms += np.mean(req**2)
        applied = self.previous_cmd if self.delay else req
        for j in range(10):
            q, v, acc, w = self.walk.sample(self.i + 0.1 * j)
            mj.mj_step1(self.m, self.d)
            self.servo.torque(self.d, q, v, acc, w, 0.35 if self.carry else 0.0, applied)
            self.grip.drive()
            mj.mj_step2(self.m, self.d)
        self.previous_cmd = req
        self.i += 1
        mj.mj_forward(self.m, self.d)
        self.observe()
        self.scores, reason = score(self, self.x, self.f.previous - prev)
        if self.carry:
            rel = self.d.xpos[self.sensor.can] - self.d.site_xpos[self.sensor.tcp]
            self.max_slip = max(self.max_slip, float(np.linalg.norm(rel - self.offset)))
            self.max_tilt = max(
                self.max_tilt,
                float(np.degrees(np.arccos(np.clip(self.d.xmat[self.sensor.can, 8], -1, 1)))),
            )
            self.min_force = min(
                self.min_force, float(self.grip.get_gripper_contact("right").min())
            )
        self.total += float(self.scores @ np.asarray(list(self.cfg["weights"].values()))) * 0.02
        self.last_error = float(np.linalg.norm(self.d.qpos[:2] - self.walk.q[self.i, :2]))
        self.max_pose = max(self.max_pose, self.last_error)
        self.failure = reason is not None
        self.finished = self.i >= self.walk.n - 1
        self.done = self.finished or self.failure
        if self.done:
            self.status = reason or ("reached" if self.last_error < 0.03 else "offset")

    def metrics(self):
        return dict(
            seed=self.id,
            level=self.level,
            route=self.kind,
            status=self.status,
            steps=self.i,
            net_distance_m=float(np.linalg.norm(self.d.qpos[:2] - self.origin[:2])),
            final_tracking_error_m=self.last_error,
            max_tracking_error_m=self.max_pose,
            residual_rms_rad=math.sqrt(self.rms / max(1, self.i)),
            return_total=self.total,
            equivalent_mass_kg=self.payload,
            carry=self.carry,
            min_finger_force_N=self.min_force if self.carry else None,
            max_offset_change_m=self.max_slip,
            max_tilt_deg=self.max_tilt,
        )


class Batch:
    def __init__(self, cfg, episodes):
        self.envs = episodes
        self.num_envs = len(episodes)
        self.device = "cpu"
        sensor = episodes[0].sensor
        self.scene = {"r1": episodes}
        self.features = torch.from_numpy(np.stack([e.obs for e in episodes]))
        self.scores = torch.zeros(self.num_envs, len(cfg["weights"]))
        self.failure = torch.zeros(self.num_envs, dtype=torch.bool)
        self.finished = self.failure.clone()
        self.cfg, self.rl = register(cfg, sensor)
        self.cfg.scene.num_envs = self.num_envs
        self.managers = Managers(self.cfg, self)
        self.events = []

    def advance(self, actions):
        for row, a in zip(self.envs, actions):
            row.step(a)
        self.features = torch.from_numpy(np.stack([e.obs for e in self.envs]))
        self.scores = torch.from_numpy(np.stack([e.scores for e in self.envs]))
        self.failure = torch.tensor([e.failure for e in self.envs])
        self.finished = torch.tensor([e.finished for e in self.envs])
        if not torch.isfinite(self.scores).all():
            raise FloatingPointError("reward error")

    def step(self, actions):
        reward, ends = self.managers.step(actions)
        if ends.any():
            ids = torch.where(ends)[0]
            for i in ids.tolist():
                e = self.envs[i]
                self.events.append(e.metrics())
                e.reset()
                self.features[i] = torch.from_numpy(e.obs)
            self.managers.reset(ids)
        return self.managers.observation(), reward, ends
