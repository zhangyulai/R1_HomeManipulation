"""Random reset sampler. Static geometry is used to admit safe starts only."""

from unittest.mock import patch
import numpy as np
import cv2
from v51 import rooms, wide
from v5.test_rooms import footprint, links
from v5.benchmark import TARGETS
from field.scene import environment
from simulation.house import config
from .homes import setup, require, release, clean


def starts(h, rng):
    with setup(h):
        m = rooms.model(h["seed"], ["can"])
    checks = links(m, h["seed"])
    distance, _ = footprint(m)
    step = 0.04
    house = config()
    x, y = (
        np.arange(house[k][0] + step / 2, house[k][1], step)
        for k in ["x_limits", "y_limits"]
    )
    xy = np.stack(np.meshgrid(x, y), axis=-1)
    dist = distance(xy.reshape(-1, 2)).reshape(len(y), len(x))
    away = np.linalg.norm(xy - np.array(h["pose"][:2]), axis=2)
    root = np.unravel_index(away.argmin(), away.shape)
    n, labels = cv2.connectedComponents((dist >= 0.58).astype("uint8"), connectivity=4)
    require(labels[root] != 0, "blocked entry")
    rail = environment(h["seed"])["rail"]
    gap = (
        np.hypot(xy[:, :, 0] - np.clip(xy[:, :, 0], -1.52, 0.88), xy[:, :, 1] - rail)
        - 0.192
    )
    valid = (labels == labels[root]) & (gap >= 0.58) & (away >= 0.64)
    indices = rng.choice(np.flatnonzero(valid), size=10, replace=False)
    mask = dict(
        cells=int(valid.sum()),
        area=float(valid.sum() * step**2),
        sha256=wide.array_hash(valid),
        checks=checks,
    )
    poses = []
    for idx in indices:
        pt = np.unravel_index(idx, valid.shape)
        poses.append(
            dict(
                pose=[*xy[pt], rng.uniform(-np.pi, np.pi)],
                clearance=dist[pt],
                distance=away[pt],
                rail_gap=gap[pt],
            )
        )
    return clean(mask), clean(poses)


def draw(h, random, name):
    i = h["index"]
    rng = np.random.default_rng(np.random.SeedSequence([random, i]))
    mask, poses = starts(h, rng)
    targets = list(rng.permutation(TARGETS))
    rows = []
    for j, pos in enumerate(poses):
        obj = str(targets[j % 5])
        rows.append(
            dict(
                **pos,
                key=540000 + 10 * i + j,
                index=i,
                map=name,
                seed=h["seed"],
                order=[obj],
                kind=("visitor", "chair")[(i + j) % 2],
                phase=float(rng.uniform(-np.pi, np.pi)),
                shift=float(rng.uniform(0.214, 0.254)),
                miss=j == 3,
                loss=j in (1, 4, 8),
                hide=3 if j == 0 else 0,
                move_can=(obj == "can" and j >= 5)
            )
        )
    return mask, rows
