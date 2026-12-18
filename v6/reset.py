"""Rejection is purely geometric and precedes any task execution."""

import cv2, numpy as np
from .house import setup, describe, clean, canonical, path, require, release, write
from field.scene import environment
from v51 import rooms
from v5.test_rooms import footprint, links
from v5.benchmark import TARGETS


def starts(spec, seed, rng):
    with setup(spec):
        m = rooms.model(seed, ["can"])
        checks = links(m, seed)
        clear, _ = footprint(m)
        xy = np.stack(
            np.meshgrid(np.arange(-4.78, 5, 0.04), np.arange(-3.48, 6.7, 0.04)), axis=-1
        )
        dist = clear(xy.reshape(-1, 2)).reshape(xy.shape[:-1])
        _, labels = cv2.connectedComponents(
            (dist > 0.415).astype("uint8"), connectivity=4
        )
        origin = np.unravel_index(
            np.linalg.norm(xy - [-0.67, 0.16], axis=-1).argmin(), dist.shape
        )
        rail = environment(seed)["rail"]
        line = np.hypot(
            xy[:, :, 0] - np.clip(xy[:, :, 0], -1.52, 0.88), xy[:, :, 1] - rail
        )
        valid = (labels == labels[origin]) & (dist >= 0.59) & (line >= 0.82)
        points = xy[valid]
        # A draw over the entire feasible region, stratified by y, one
        # independent uniform index per decile; no task outcome in sampler.
        selected = np.array(
            [g[rng.integers(len(g))] for g in np.array_split(points, 10)]
        )
        rng.shuffle(selected)
        headings = rng.uniform(-np.pi, np.pi, 10)
        checks.update(
            area_m2=len(points) * 0.04**2,
            cells=len(points),
            min_gap=float(min(clear(selected))),
            shape=valid.shape,
        )
        return np.c_[selected, headings].tolist(), clean(checks)


def draw(nonce, first=600000):
    rng = np.random.default_rng(nonce)
    seeds = rng.choice(np.arange(100000, 990000), size=10, replace=False)
    cases = []
    for i, key in enumerate(seeds):
        seed = int(key)
        plan = describe(i, nonce)
        poses, checks = starts(plan, seed, rng)
        release()
        labels = rng.permutation(TARGETS)
        for j, pose in enumerate(poses):
            cases.append(
                dict(
                    key=first + i * 10 + j,
                    index=i,
                    home=plan,
                    checks=checks,
                    seed=seed,
                    pose=pose,
                    phase=float(rng.uniform(-np.pi, np.pi)),
                    miss=j in [2, 6],
                    kind="visitor",
                    order=[str(labels[j % 5])],
                )
            )
    return clean(cases)


if __name__ == "__main__":
    from scripts.safety import guard

    guard()
    out = path("development")
    require(not out.exists(), "already sampled")
    data = draw(202016, 610000)
    write(out, data)
    for x in data[:12]:
        print(x["key"], np.round(x["pose"], 2))
