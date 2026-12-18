"""Simulation-only generation. The planner never receives the apartment transform."""

from xml.etree import ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from controllers.locomotion import rot
from field import scene, mission
from field.rig import settings
from v41 import objects
from unittest.mock import patch

_build_points = mission.layout


def start(seed):
    """A random unobstructed patch in the kitchen or central aisle, full yaw."""
    rng = np.random.default_rng(seed + 701156)
    env = scene.environment(seed)
    zones = [
        ((-1.62, -0.30), (-0.48, 0.68)),
        ((-0.39, -0.94), (0.02, 0.65)),
        ((-0.22, -2.66), (0.14, -1.18)),
        ((-0.69, 0.65), (0.19, 1.37)),
    ]
    zone = rng.integers(len(zones))
    for _ in range(300):
        p = rng.uniform(*zones[zone])
        if np.linalg.norm(p - env["stool"]) < 0.81:
            continue
        if p[1] > env["rail"] - 0.78:
            continue
        if any(
            np.linalg.norm(
                np.maximum(
                    np.abs(rot(-settings(seed)["angles"][k]) @ (p - env[k]))
                    - [0.35, 0.60],
                    0,
                )
            )
            < 0.52
            for k in "AC"
        ):
            continue
        if p[1] < -0.5 and p[0] < -0.45:
            continue
        return np.r_[p, rng.uniform(-np.pi, np.pi)]
    raise ValueError("no unobstructed initial station")


def localize(root, seed):
    # Change the simulator's *coordinate convention* once, at model compile time.
    # Free bodies are initialized by reset; no runtime body transforms.
    p = start(seed)
    off = -rot(-p[2]) @ p[:2]
    world = root.find("worldbody")
    for item in list(world):
        if item.tag == "body" and item.get("name") != "courier":
            continue
        ix = list(world).index(item)
        f = ET.Element(
            "frame",
            pos=f"{off[0]} {off[1]} 0",
            quat=f"{np.cos(p[2]/2)} 0 0 {-np.sin(p[2]/2)}",
        )
        world.remove(item)
        world.insert(ix, f)
        f.append(item)


def model(seed, order):
    from . import rooms

    return rooms.model(seed, order, transform=lambda root: localize(root, seed))


def catalogue(order):
    return objects.catalogue(order)


def points(seed, order):
    p = start(seed)
    with patch.object(mission, "family", objects.family):
        _, props, source = _build_points(seed, order)
    states = {
        name: [*(rot(-p[2]) @ (np.array(x[:2]) - p[:2])), x[2] - p[2]]
        for name, x in props.items()
    }
    # Existing reset adds this jitter. Position jitter has already been sampled
    # by start(); the physical foot centre defines the origin of the new frame.
    offset = -np.random.default_rng(seed + 14713).uniform(-0.015, 0.015, 3)
    return offset, states, source


def presentation(m, qpos, seed):
    """Rigid change of basis for offline external framing only."""
    p = start(seed)
    q = np.array(qpos, dtype=float, copy=True)
    for j in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE):
        a = m.jnt_qposadr[j]
        q[:, a : a + 2] = q[:, a : a + 2] @ rot(p[2]).T + p[:2]
        idx = a + np.array([4, 5, 6, 3])
        q[:, idx] = (
            Rotation.from_rotvec([0, 0, p[2]]) * Rotation.from_quat(q[:, idx])
        ).as_quat()
    return q
