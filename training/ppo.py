"""Clipped PPO with GAE. Sampling uses CPU and exact log probabilities of pre-filter actions."""

import math
import os
import torch
import numpy as np
from torch import nn
from torch.distributions import Normal
from training.policy import safe


def network(din, hidden, out, gain):
    layers = []
    for size in hidden:
        layer = nn.Linear(din, size)
        nn.init.orthogonal_(layer.weight, math.sqrt(2.0))
        nn.init.zeros_(layer.bias)
        layers.extend([layer, nn.ELU()])
        din = size
    layers.append(nn.Linear(din, out))
    nn.init.orthogonal_(layers[-1].weight, gain)
    nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, sensor, cfg):
        super().__init__()
        self.actor = network(sensor.size, cfg["hidden"], sensor.nleg, 0.014)
        self.critic = network(sensor.size, cfg["hidden"], 1, 1.0)
        self.logstd = nn.Parameter(torch.full((sensor.nleg,), math.log(cfg["initial_std"])))

    def predict(self, x):
        return Normal(self.actor(x), self.logstd.exp()), self.critic(x).flatten()

    def export(self, sensor, cfg, file):
        p = safe(file)
        tmp = safe(str(p) + ".part")
        matrices = [layer for layer in self.actor if isinstance(layer, nn.Linear)]
        params = {f"w{i}": mat.weight.detach().numpy() for i, mat in enumerate(matrices)}
        params.update({f"b{i}": mat.bias.detach().numpy() for i, mat in enumerate(matrices)})
        with tmp.open("wb") as out:
            np.savez_compressed(
                out,
                **params,
                layers=len(matrices),
                names=sensor.names,
                action_scale=cfg["action_scale"],
                command_filter=cfg["command_filter"],
            )
        os.replace(tmp, p)


@torch.no_grad()
def rollout(batch, net, cfg):
    x = batch.managers.observation()
    t = cfg["horizon"]
    obs = torch.empty(t, *x.shape)
    acts = torch.empty(t, len(x), batch.managers.actions.total_action_dim)
    values, logs, rewards, ongoing, advantages = torch.empty(5, t, len(x))
    terms = torch.zeros(batch.scores.shape[1])
    for i in range(t):
        dist, values[i] = net.predict(x)
        acts[i] = dist.sample()
        logs[i] = dist.log_prob(acts[i]).sum(1)
        obs[i] = x
        x, r, done = batch.step(acts[i])
        terms += batch.scores.mean(0)
        rewards[i] = r
        ongoing[i] = ~done
    last = net.critic(x).flatten()
    next_adv = torch.zeros_like(last)
    for i in reversed(range(t)):
        factor = cfg["gamma"] * ongoing[i]
        delta = rewards[i] + factor * last - values[i]
        next_adv = delta + cfg["gae_lambda"] * factor * next_adv
        advantages[i] = next_adv
        last = values[i]
    returns = values + advantages
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-6)
    tensors = [item.flatten(0, 1) for item in (obs, acts, logs, advantages, returns)]
    if any(not torch.isfinite(x).all() for x in tensors):
        raise FloatingPointError("invalid rollout")
    return tensors, float(rewards.mean()), dict(zip(cfg["weights"], (terms / t).tolist()))


def optimize(net, optimizer, samples, cfg):
    loss_rows = []
    start = nn.utils.parameters_to_vector(net.actor.parameters()).detach().clone()
    for epoch in range(cfg["epochs"]):
        for idx in torch.randperm(len(samples[0])).chunk(cfg["mini_batches"]):
            x, a, logs, adv, ret = [arr[idx] for arr in samples]
            dist, value = net.predict(x)
            diff = dist.log_prob(a).sum(1) - logs
            ratio = diff.exp()
            pg = -torch.minimum(
                adv * ratio, adv * ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"])
            ).mean()
            vf = (value - ret).square().mean()
            entropy = dist.entropy().sum(1).mean()
            kl = ((ratio - 1) - diff).detach().mean()
            loss = pg + cfg["value_coef"] * vf - cfg["entropy"] * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            loss_rows.append([float(t.detach()) for t in (pg, vf, entropy, kl)])
        if float(kl) > cfg["target_kl"]:
            break
    change = nn.utils.parameters_to_vector(net.actor.parameters()).detach() - start
    if not torch.isfinite(change).all():
        raise FloatingPointError("PPO divergence")
    return dict(
        policy_loss=float(np.mean(loss_rows, axis=0)[0]),
        value_loss=float(np.mean(loss_rows, axis=0)[1]),
        entropy=float(np.mean(loss_rows, axis=0)[2]),
        kl=float(np.mean(loss_rows, axis=0)[3]),
        actor_update=float(change.norm()),
        epochs=epoch + 1,
    )
