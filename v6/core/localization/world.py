"""Simulator setup and offline scoring only. All policy coordinates are local."""

from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np
from controllers.locomotion import rot
from field.scene import environment
from field.rig import settings
from v5 import world as base
from v5.test_rooms import footprint
from v41.objects import catalogue
from . import rooms

SCENES = tuple(range(8510, 8520))
REFERENCE = np.array([-0.67, 0.16, 0.0])


def spawn(seed, key):
    if key is None:
        return REFERENCE.copy()
    rng = np.random.default_rng(key + 81405)
    zones = [
        ((-1.87, -0.31), (-0.50, 0.64)),
        ((-0.47, -1.00), (0.08, 0.67)),
        ((-0.25, -2.68), (0.18, -1.16)),
        ((-0.65, 0.60), (0.35, 1.40)),
    ]
    env = environment(seed)
    for _ in range(400):
        p = rng.uniform(*zones[rng.integers(len(zones))])
        if (
            np.linalg.norm(p - env["stool"]) < 0.85
            or p[1] > env["rail"] - 0.80
            or np.linalg.norm(p - REFERENCE[:2]) < 0.64
        ):
            continue
        if any(
            np.linalg.norm(
                np.maximum(
                    np.abs(rot(-settings(seed)["angles"][k]) @ (p - env[k]))
                    - [0.35, 0.60],
                    0,
                )
            )
            < 0.55
            for k in "AC"
        ):
            continue
        return np.r_[p, rng.uniform(-np.pi, np.pi)]
    raise ValueError("No safe reset patch")


class Reset:
    catalogue = staticmethod(catalogue)

    def __init__(self, pose):
        self.pose = np.asarray(pose, float)

    def model(self, seed, order):
        with patch.object(base, "start", lambda _: self.pose):
            return rooms.model(
                seed, order, transform=lambda root: base.localize(root, seed)
            )

    def points(self, seed, order):
        with patch.object(base, "start", lambda _: self.pose):
            return base.points(seed, order)


def presentation(m, qpos, run):
    p = np.asarray(run["apartment_start"])
    with patch.object(base, "start", lambda _: p):
        return base.presentation(m, qpos, run["seed"])


def score_pose(ref, start, match):
    if not match:
        return None
    p = np.r_[rot(-ref[2]) @ (start[:2] - ref[:2]), start[2] - ref[2]]
    d = p - np.asarray(match["xytheta"])
    return dict(
        distance_m=float(np.linalg.norm(p[:2])),
        xy_mm=float(1000 * np.linalg.norm(d[:2])),
        yaw_deg=float(abs(np.rad2deg(np.arctan2(np.sin(d[2]), np.cos(d[2]))))),
    )


def coverage(m, grid):
    """Offline recall over the connected free floor, independent of which points the scan reached."""
    dist, _ = footprint(m)
    j, i = np.indices(grid.static.shape)
    loc = grid.xy(np.c_[i.ravel(), j.ravel()])
    mask = (dist(loc) > 0.34).reshape(i.shape)
    labels = cv2.connectedComponents(mask.astype("uint8"), connectivity=4)[1]
    home = labels[tuple(grid.ij([0, 0])[::-1])]
    assert home
    target = labels == home
    n = int(target.sum())

    def count(x):
        return int((target & x).sum())

    return dict(
        total=n,
        radius_m=0.34,
        known=count(grid.static > 0),
        marked_free=count(grid.static == 1),
        recall=count(grid.static > 0) / n,
        free_recall=count(grid.static == 1) / n,
        area_m2=n * grid.resolution**2,
    )
