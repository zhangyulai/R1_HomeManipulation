"""R1 task registration and manager orchestration over independent native MuJoCo states.

We use MJLab's public action, observation, reward and termination managers with
a CPU environment adapter. No MJX or Warp dynamics are substituted.
"""

from dataclasses import dataclass
from copy import deepcopy

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionManager, ActionTerm, ActionTermCfg
from mjlab.managers import (
    ObservationManager,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardManager,
    RewardTermCfg,
    TerminationManager,
    TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.tasks.registry import register_mjlab_task, list_tasks, load_env_cfg, load_rl_cfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlModelCfg, RslRlPpoAlgorithmCfg


class LegAction(ActionTerm):
    """Route a residual to each native 20-millisecond control tick."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.raw = torch.zeros((env.num_envs, cfg.nleg), device=env.device)

    @property
    def raw_action(self):
        return self.raw

    @property
    def action_dim(self):
        return self.cfg.nleg

    def process_actions(self, actions):
        self.raw.copy_(actions)

    def apply_actions(self):
        self._env.advance(self.raw.numpy())


@dataclass(kw_only=True)
class LegActionCfg(ActionTermCfg):
    nleg: int

    def build(self, env):
        return LegAction(self, env)


def term_observation(env, start, end):
    return env.features[:, start:end]


def term_reward(env, idx):
    return env.scores[:, idx]


def term_failure(env):
    return env.failure


def term_timeout(env):
    return env.finished


def register(cfg, sensor):
    task = cfg["task"]
    if task not in list_tasks():
        fields = {
            key: ObservationTermCfg(func=term_observation, params=dict(start=a, end=b))
            for key, (a, b) in sensor.fields.items()
        }
        ecfg = ManagerBasedRlEnvCfg(
            decimation=10,
            scene=SceneCfg(num_envs=cfg["num_envs"]),
            seed=cfg["seed"],
            events={},
            observations={"actor": ObservationGroupCfg(terms=fields, enable_corruption=False)},
            actions={"leg_residual": LegActionCfg(entity_name="r1", nleg=sensor.nleg)},
            rewards={
                name: RewardTermCfg(func=term_reward, weight=w, params={"idx": i})
                for i, (name, w) in enumerate(cfg["weights"].items())
            },
            terminations={
                "failure": TerminationTermCfg(func=term_failure),
                "finish": TerminationTermCfg(func=term_timeout, time_out=True),
            },
            episode_length_s=90.0,
            scale_rewards_by_dt=True,
        )
        play = deepcopy(ecfg)
        play.scene.num_envs = 1
        rcfg = RslRlOnPolicyRunnerCfg(
            actor=RslRlModelCfg(
                hidden_dims=tuple(cfg["hidden"]),
                activation="elu",
                distribution_cfg=dict(
                    class_name="GaussianDistribution",
                    init_std=cfg["initial_std"],
                    std_type="scalar",
                ),
            ),
            critic=RslRlModelCfg(hidden_dims=tuple(cfg["hidden"]), activation="elu"),
            algorithm=RslRlPpoAlgorithmCfg(
                clip_param=cfg["clip"],
                entropy_coef=cfg["entropy"],
                num_learning_epochs=cfg["epochs"],
                num_mini_batches=cfg["mini_batches"],
                learning_rate=cfg["learning_rate"],
                gamma=cfg["gamma"],
                lam=cfg["gae_lambda"],
                desired_kl=cfg["target_kl"],
                max_grad_norm=cfg["grad_norm"],
                schedule="fixed",
                value_loss_coef=cfg["value_coef"],
                use_clipped_value_loss=False,
            ),
            num_steps_per_env=cfg["horizon"],
            max_iterations=cfg["iterations"],
            experiment_name="r1_home_residual",
            logger="tensorboard",
        )
        register_mjlab_task(task, ecfg, play, rcfg)
    return load_env_cfg(task), load_rl_cfg(task)


class Managers:
    def __init__(self, cfg, env):
        env.max_episode_length_s = cfg.episode_length_s
        self.obs = ObservationManager(cfg.observations, env)
        self.actions = ActionManager(cfg.actions, env)
        self.rewards = RewardManager(cfg.rewards, env, scale_by_dt=cfg.scale_rewards_by_dt)
        self.termination = TerminationManager(cfg.terminations, env)

    def reset(self, ids=None):
        for manager in (self.obs, self.actions, self.rewards, self.termination):
            manager.reset(ids)

    def observation(self):
        return self.obs.compute(update_history=True)["actor"]

    def step(self, a):
        self.actions.process_action(a)
        self.actions.apply_action()
        reward = self.rewards.compute(0.02).clone()
        ends = self.termination.compute().clone()
        return reward, ends


if __name__ == "__main__":
    from training.policy import config, Sense, safe
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(safe("assets/robots/r1/r1.xml")))
    s = Sense(m)
    c = config()
    ec, rc = register(c, s)
    print(c["task"], ec.decimation, rc.num_steps_per_env)
