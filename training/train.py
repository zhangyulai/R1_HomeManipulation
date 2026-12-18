"""Train and validate the bounded 12-joint residual. No external loggers or uploads."""

import argparse
from collections import Counter
import csv
import fcntl
import gc
import json
import os
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from training.policy import config, Sense, safe, save_json
from training.env import Batch, Episode, model, variations
from training.ppo import ActorCritic, rollout, optimize
from training.preflight import check, geometry_hash, gpu


def save(name, state):
    path = safe("checkpoints/" + name)
    tmp = safe(str(path) + ".part")
    torch.save(state, tmp)
    os.replace(tmp, path)


def level_at(i):
    for stop, level in ((3, 1), (12, 2), (18, 3), (24, 4), (32, 5), (40, 6), (56, 7)):
        if i <= stop:
            return level
    return 8


@torch.no_grad()
def validate(policy, m):
    rows = []
    for seed, level in ((17001, 2), (17002, 5), (17003, 6), (17004, 8)):
        e = Episode(m, config(), seed, level)
        while not e.done:
            action = policy.actor(torch.from_numpy(e.obs)).numpy()
            e.step(action)
        rows.append(e.metrics())
    return rows


def curves(records):
    target = safe("outputs/reports/training_curves.csv")
    keys = [
        "iteration",
        "level",
        "steps",
        "mean_reward",
        "actor_update",
        "policy_loss",
        "value_loss",
        "entropy",
        "kl",
    ]
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys + list(records[-1]["terms"].keys()))
        writer.writeheader()
        for row in records:
            writer.writerow({**{k: row[k] for k in keys}, **row["terms"]})


def train(cfg, m, args):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    sensor = Sense(m)
    policy = ActorCritic(sensor, cfg)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["learning_rate"], eps=1.0e-5)
    latest = safe("checkpoints/latest.pt")
    records = []
    best = -1.0e8
    n = cfg["num_envs"]
    if latest.exists():
        old = torch.load(latest, weights_only=True, map_location="cpu")
        assert (
            old["config"] == cfg and old["names"] == sensor.names
        ), "Use matching checkpoint and config"
        policy.load_state_dict(old["network"])
        optimizer.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["torch_rng"])
        records = old["records"]
        best = old["best"]
        n = old["num_envs"]
        print("Resume from", len(records), flush=True)
    target = args.iterations or cfg["iterations"]
    if len(records) >= target:
        print("Checkpoint already at requested target")
        return
    writer = SummaryWriter(str(safe("logs/ppo_tensorboard")), flush_secs=3)
    batch = None
    level = None
    start = time.perf_counter()
    steps = records[-1]["steps"] if records else 0
    for i in range(len(records) + 1, target + 1):
        if level != level_at(i):
            level = level_at(i)
            batch = None
            gc.collect()
        while True:
            try:
                if batch is None:
                    domains = variations(m, n, cfg["seed"] + 100 * level, level)
                    episodes = [
                        Episode(p, cfg, cfg["seed"] + 100 * i + j, level, d)
                        for j, (p, d) in enumerate(domains)
                    ]
                    batch = Batch(cfg, episodes)
                    print(
                        "Lesson",
                        level,
                        "N",
                        n,
                        "starts",
                        [(e.kind, e.id) for e in episodes],
                        flush=True,
                    )
                samples, reward, terms = rollout(batch, policy, cfg)
                break
            except (torch.OutOfMemoryError, MemoryError):
                if n < 2:
                    raise
                batch = None
                gc.collect()
                n = max(1, n // 2)
                print("Reducing CPU environments after memory exhaustion", n, flush=True)
        update = optimize(policy, optimizer, samples, cfg)
        steps += n * cfg["horizon"]
        row = dict(
            iteration=i,
            level=level,
            steps=steps,
            mean_reward=reward,
            terms=terms,
            **update,
            episodes=json.loads(json.dumps(batch.events)),
            domains=[e.domain for e in batch.envs],
        )
        batch.events.clear()
        records.append(row)
        for key in ("mean_reward", "policy_loss", "value_loss", "entropy", "kl", "actor_update"):
            writer.add_scalar("ppo/" + key, row[key], i)
        for key, value in terms.items():
            writer.add_scalar("reward/" + key, value, i)
        improved = False
        if (i >= cfg["validation_interval"] and i % cfg["validation_interval"] == 0) or i == target:
            rows = validate(policy, m)
            sr = sum(r["status"] == "reached" for r in rows) / len(rows)
            efficiency = float(np.mean([r["return_total"] / r["steps"] for r in rows]))
            score = sr + efficiency
            row.update(validation=rows, validation_rate=sr, score=score)
            writer.add_scalar("validation/standing", sr, i)
            # Select the deployable network only after real-grasp training starts.
            if score > best and (level >= 5 or target < 25):
                improved = True
                best = score
            print("Validation", i, round(score, 6), sr, "best", improved, flush=True)
        state = dict(
            config=cfg,
            names=sensor.names,
            network=policy.state_dict(),
            optimizer=optimizer.state_dict(),
            records=json.loads(json.dumps(records)),
            best=best,
            num_envs=n,
            torch_rng=torch.get_rng_state(),
        )
        if improved:
            save("best.pt", state)
            policy.export(sensor, cfg, "checkpoints/leg_policy.npz")
        if level_at(i + 1) != level or i == target:
            save(f"level_{level:02d}_step_{steps}.pt", state)
        save("latest.pt", state)
        print(
            "PPO",
            i,
            level,
            steps,
            round(reward, 4),
            row["actor_update"],
            dict(Counter(e["status"] for e in row["episodes"])),
            round(time.perf_counter() - start, 2),
            flush=True,
        )
        save_json(
            "outputs/reports/training_run.json",
            dict(
                records=records,
                config=cfg,
                steps=steps,
                best=best,
                geometry_sha256=geometry_hash(m),
                gpu=gpu() if i == target else None,
            ),
        )
        curves(records)
    writer.close()
    from training.charts import draw

    draw()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    with safe("logs/ppo.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Residual training is already running")
            return
        cfg = config()
        m = model(house=False)
        report = safe("outputs/reports/training_preflight.json")
        if (
            args.preflight
            or not report.exists()
            or json.loads(report.read_text())["geometry_sha256"] != geometry_hash(m)
        ):
            check(cfg, m)
        if not args.preflight:
            train(cfg, m, args)


if __name__ == "__main__":
    main()
