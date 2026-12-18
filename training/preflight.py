"""Check singleton and batched dynamics and run one real disposable PPO update."""

from hashlib import sha256
from importlib.metadata import version
import json
import subprocess
import time

import numpy as np
import mujoco as mj
import torch

from training.env import Batch, Episode, model
from training.policy import config, safe, save_json, Sense
from training.ppo import ActorCritic, rollout, optimize


def gpu():
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ]
        name, free, total = (
            subprocess.check_output(cmd, text=True, timeout=3).splitlines()[0].split(",")
        )
        return dict(name=name, free_mib=int(free), total_mib=int(total))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def geometry_hash(m):
    h = sha256()
    for x in (
        m.jnt_range,
        m.actuator_trnid,
        m.actuator_ctrlrange,
        m.body_mass,
        m.body_inertia,
        m.body_pos,
        m.site_pos,
        m.geom_size,
    ):
        h.update(x.tobytes())
    return h.hexdigest()


def check(cfg, m):
    torch.set_num_threads(1)
    torch.manual_seed(721)
    sense = Sense(m)
    save_json(
        "outputs/reports/training_observations.json",
        dict(
            num_obs=sense.size,
            num_actions=sense.nleg,
            name_order=sense.names,
            half_open_indices=sense.fields,
        ),
    )
    result = dict(
        mjlab=version("mjlab"),
        mujoco=mj.__version__,
        torch=torch.__version__,
        gpu_before=gpu(),
        device="cpu",
        physics_step_s=m.opt.timestep,
        control_hz=1 / (10 * m.opt.timestep),
        geometry_sha256=geometry_hash(m),
        tests=[],
    )
    assert abs(m.opt.timestep - 0.002) < 1.0e-12 and m.nq == 44 and m.nv == 42
    for n in [1, 16, 64]:
        start = time.perf_counter()
        envs = [Episode(m, cfg, 4200 + j, 2) for j in range(n)]
        b = Batch(cfg, envs)
        ref = Episode(m, cfg, 4200, 2)
        maxerr = np.zeros(4)
        assert len(set(id(e.d) for e in envs)) == n
        for _ in range(8):
            a = torch.randn(n, sense.nleg) * 0.14
            x, r, done = b.step(a)
            ref.step(a[0].numpy())
            assert not ref.done and not done[0]
            pairs = [
                (ref.d.qpos, envs[0].d.qpos),
                (ref.d.qvel, envs[0].d.qvel),
                (ref.obs, x[0].numpy()),
                (ref.scores @ np.asarray(list(cfg["weights"].values())) * 0.02, r[0].item()),
            ]
            maxerr = np.maximum(maxerr, [np.max(np.abs(u - v)) for u, v in pairs])
        assert np.max(maxerr) < 1.0e-6, maxerr
        row = dict(
            num_envs=n,
            steps_per_env=8,
            max_abs_qpos_qvel_obs_reward=maxerr.tolist(),
            seconds=time.perf_counter() - start,
        )
        print(row, flush=True)
        result["tests"].append(row)
        del b, envs
    pcfg = dict(cfg, horizon=12)
    b = Batch(cfg, [Episode(m, cfg, 4170 + j, 2) for j in range(cfg["num_envs"])])
    nn = ActorCritic(sense, cfg)
    opt = torch.optim.Adam(nn.parameters(), lr=cfg["learning_rate"])
    samples, _, _ = rollout(b, nn, pcfg)
    update = optimize(nn, opt, samples, cfg)
    assert update["actor_update"] > 0
    result.update(discarded_update=update, gpu_after=gpu(), task=cfg["task"])
    save_json("outputs/reports/training_preflight.json", result)
    print("PPO test update", update, flush=True)
    return result


if __name__ == "__main__":
    check(config(), model(house=False))
