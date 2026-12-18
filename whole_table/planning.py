"""Evaluate edge, hand, whole-body posture and free-space grasp proposals in camera coordinates."""

import numpy as np
import mujoco as mj
from controllers.arm_ik import Arm, MIRROR
from controllers.locomotion import rot, H
from simulation.tabletop import SPECS
from simulation.scene_builder import TASK
from manipulation.skills import local, LIFT

PI = np.pi
EDGES = {"west": 0.0, "east": PI, "north": -PI / 2, "south": PI / 2}
# Forward reach, lateral magnitude, waist yaw/roll, forward weight shift, height.
POSTURES = [
    (0.406, 0.205, 0.15, 0.01, -0.039, 0.698),
    (0.45, 0.196, 0.37, 0.029, -0.031, 0.693),
    (0.491, 0.188, 0.55, 0.055, -0.025, 0.689),
    (0.528, 0.174, 0.73, 0.085, -0.021, 0.684),
    (0.553, 0.156, 0.87, 0.115, -0.019, 0.680),
]
ZC = 0.975


def folded(arm, station):
    q = arm.stand(station)
    sign = 1 if arm.side == "left" else -1
    q = arm.solve(q, local(station, np.array([0.24, sign * 0.238, ZC])), pitch=0.056)
    q[arm.other] = MIRROR * q[arm.axes]
    q[35:37] = [0.25, 0.0]
    return q


def base_for(arm, station, pose):
    x, y, w, roll, dx, h = pose
    sign = 1 if arm.side == "left" else -1
    q = arm.stand(station, x=dx, y=sign * 0.005, height=h)
    q[19:21] = [-sign * roll, -sign * w]
    q[35:37] = [0.23, sign * 0.18]
    q[arm.other] = folded(arm, station)[arm.other]
    return q


def candidates(m, hit, scene):
    name = hit["name"]
    xyz = np.asarray(hit["xyz"])
    tip = xyz + [0, 0, 0.007 if name == "apple" else 0.0]
    a = np.array(TASK["table_A"])
    proposals = []
    for side, sign in [("right", -1), ("left", 1)]:
        arm = Arm(m, side)
        for i, pose in enumerate(POSTURES):
            x, y, w, roll, dx, h = pose
            rel = np.array([x, sign * y])
            origin = np.zeros(3)
            try:
                b = base_for(arm, origin, pose)
                test = np.r_[rel, tip[2]]
                grip = arm.solve(b, test, pitch=-0.067 if name == "apple" else 0.0)
                M = arm.d.xmat[m.site_bodyid[arm.site]].reshape(3, 3)
                phi = float(np.arctan2(M[1, 0], M[0, 0]))
                pre = arm.solve(b, test, 0.105, pitch=-0.067 if name == "apple" else 0.0)
                top = arm.solve(b, test + [0, 0, LIFT], pitch=0.035)
            except ValueError:
                continue
            margin = min(
                np.minimum(q[arm.axes] - arm.lo, arm.hi - q[arm.axes]).min()
                for q in (grip, pre, top)
            )
            for edge, normal in EDGES.items():
                n = rot(normal)[:, 0]
                depth = float((xyz[:2] - a[:2]) @ n + abs(n) @ a[3:] / 2)
                if depth > 0.398:
                    continue
                if name == "box":
                    angles = [hit["yaw"] - phi]
                else:
                    angles = [0.0, -0.19 * sign, 0.28 * sign]
                for angle in angles:
                    if abs(angle) > 0.67:
                        continue
                    yaw = normal + angle
                    station = np.r_[xyz[:2] - rot(yaw) @ rel, yaw]
                    gap = float((xyz[:2] - station[:2]) @ n - depth)
                    if gap < 0.157 + 0.065 * abs(np.sin(angle)) or gap > 0.43:
                        continue
                    if edge == "south" and station[0] < 0.12:
                        continue
                    # Sweep the fingers, housing and forearm past the other observed instances.
                    ray = rot(yaw + phi)[:, 0]
                    closest = 1.0
                    for obj in scene:
                        delta = np.asarray(obj["xyz"][:2]) - xyz[:2]
                        if np.linalg.norm(delta) < 0.045:
                            continue
                        nearest = delta - ray * np.clip(delta @ ray, -0.294, 0.028)
                        closest = min(closest, float(np.linalg.norm(nearest)))
                    if closest < 0.093:
                        continue
                    travel = {"west": 0.0, "north": 0.081, "south": 0.12, "east": 0.16}[edge]
                    cross = abs((station[:2] - a[:2]) @ rot(normal)[:, 1])
                    score = (
                        i * 0.068
                        + travel
                        + 0.18 * cross
                        + 0.08 * abs(angle)
                        + 0.04 * abs(phi)
                        + 0.13 * abs(gap - 0.26)
                        + 0.001 / (0.005 + margin)
                        + 0.004 / closest
                    )
                    proposals.append(
                        dict(
                            edge=edge,
                            station=station.tolist(),
                            gap=gap,
                            depth=depth,
                            side=side,
                            posture=i,
                            arm_yaw=phi,
                            grasp_yaw=yaw + phi,
                            approach_clearance=closest,
                            score=float(score),
                        )
                    )
    return sorted(proposals, key=lambda x: x["score"])


def reach(arm, plan, xyz):
    goal = np.array(plan["station"])
    base = base_for(arm, goal, POSTURES[plan["posture"]])
    pre = arm.solve(base, xyz, 0.105, pitch=-0.067 if xyz[2] < 0.782 else 0.0)
    # Approach high to pass above neighbouring items, then lower behind the target.
    above = arm.solve(base, xyz + [0.0, 0.0, 0.104], 0.105, pitch=0.018)
    return above, pre
