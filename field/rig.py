"""Locked perturbation distribution, separate from perception and control."""

from dataclasses import replace
import numpy as np
from controllers.locomotion import rot


def settings(seed):
    rng = np.random.default_rng(seed + 904773)
    level = (seed // 5) % 3
    a = (1.25, 4.0, 10.0)[level]
    g = (0.085, 0.18, 0.27)[level]
    v = (0.10, 0.22, 0.37)[level]
    return dict(
        level=level,
        angles={k: float(np.deg2rad(rng.uniform(-a, a))) for k in "ABC"},
        light=float(rng.uniform(1 - g, 1 + g)),
        speed_scale=float(rng.uniform(1 - v, 1 + v)),
        sigma_mm=float(rng.uniform(0.15, (0.45, 0.85, 1.45)[level])),
        occlusion=float(rng.uniform(0.06, (0.13, 0.23, 0.32)[level])),
        occlusion_u=float(rng.uniform(0.28, 0.72)),
    )


class Impairment:
    """Partial shutter over the first head image, independent depth noise on all exposures."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed + 47321)
        self.config = settings(seed)
        self.n = 0

    def __call__(self, frame, stage):
        depth = frame.depth.copy()
        rgb = frame.rgb
        depth += self.rng.standard_normal(depth.shape, dtype=np.float32) * (
            self.config["sigma_mm"] * 0.001
        )
        if self.n == 0:
            h, w = depth.shape
            mid = self.config["occlusion_u"]
            width = self.config["occlusion"]
            a, b = round(w * (mid - 0.5 * width)), round(w * (mid + 0.5 * width))
            rgb = rgb.copy()
            rgb[:, a:b] = 0
            depth[:, a:b] = 0.025
        self.n += 1
        return replace(frame, rgb=rgb, depth=depth)


def turn(geoms, center, yaw):
    from scipy.spatial.transform import Rotation
    from simulation.scene_builder import fmt

    for g in geoms:
        pos = np.fromstring(g.get("pos"), sep=" ")
        pos[:2] = center + rot(yaw) @ (pos[:2] - center)
        g.set("pos", fmt(pos))
        if "euler" in g.attrib:
            r = Rotation.from_euler(
                "XYZ", np.fromstring(g.attrib.pop("euler"), sep=" ")
            )
        else:
            r = Rotation.from_quat(
                np.roll(np.fromstring(g.get("quat", "1 0 0 0"), sep=" "), -1)
            )
        g.set("quat", fmt(np.roll((Rotation.from_euler("z", yaw) * r).as_quat(), 1)))
