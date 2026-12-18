"""Perimeter routing. Walk trajectories use inverse dynamics and contact-supported steps."""

import numpy as np
from controllers.locomotion import Walk, REST, rot
from tasks.state_machine import Fault
from tasks.can_transport import heading
from .planning import folded, EDGES, PI


def angle(a):
    return (a + PI) % (2 * PI) - PI


def route_to_a(plan):
    dock = np.array(plan["station"])
    edge = plan["edge"]
    points = []

    def key(x, y, yaw):
        points.append(np.array([x, y, yaw]))

    # First leave the near edge, then take the safe lane beside the worktop.
    if edge == "west":
        key(-0.16, dock[1], 0.0)
    elif edge == "north":
        key(-0.18, 0.97, PI / 2)
        key(-0.18, 1.09, 0.0)
        key(dock[0], 1.09, 0.0)
        key(dock[0], 1.09, -PI / 2)
    elif edge == "south":
        key(-0.18, -0.97, -PI / 2)
        key(-0.18, -1.09, 0.0)
        key(dock[0], -1.09, 0.0)
        key(dock[0], -1.09, PI / 2)
    else:
        dy = 1 if dock[1] >= 0 else -1
        key(-0.2, dy * 1.02, dy * PI / 2)
        key(-0.2, dy * 1.12, 0.0)
        key(1.49, dy * 1.12, 0.0)
        key(1.49, dy * 1.12, -dy * PI / 2)
        key(1.49, dock[1], -dy * PI / 2)
        key(1.49, dock[1], PI)
    points.append(dock)
    return points


def retreat(plan, b):
    edge = plan["edge"]
    x, y, yaw = plan["station"]
    bx = b[0]
    if edge == "west":
        p = [[-0.58, y, 0.0], [-0.58, y, PI / 2]]
    elif edge == "north":
        p = [[x, 1.16, -PI / 2], [x, 1.16, PI], [-0.57, 1.16, PI], [-0.57, 1.16, PI / 2]]
    elif edge == "south":
        p = [[x, -1.08, PI / 2], [x, -1.08, PI], [-0.44, -1.08, PI], [-0.44, -1.08, PI / 2]]
    else:
        p = [
            [1.47, y, PI],
            [1.47, y, PI / 2],
            [1.47, 1.12, PI / 2],
            [1.47, 1.12, PI],
            [-0.35, 1.12, PI],
            [-0.35, 1.12, PI / 2],
        ]
    return [np.array(v) for v in p]


class Walker:
    def __init__(self, r, start):
        self.r = r
        self.at = start.copy()
        self.log = []
        self.upper = REST.copy()
        self.length = 0.0
        self.loaded = 0.0

    def tuck(self):
        r = self.r
        goal = folded(r.arm, self.at)
        r.move(goal, 1.22, r.phase)
        self.upper = goal[r.body.iq[12:26]].copy()

    def walk(self, goal):
        r = self.r
        v = np.asarray(goal, dtype=float).copy()
        start = self.at.copy()
        # Preserve the requested final yaw representative for later IK interpolation.
        start[2] = v[2] - angle(v[2] - start[2])
        diff = v - start
        dist = float(np.linalg.norm(diff[:2]))
        if dist < 0.003 and abs(diff[2]) < 0.003:
            self.at = v
            return
        # For side steps move the outer leg first and keep the swing foot out
        # of the stance ankle's swept volume. This also bounds oblique arcs.
        directions = np.linspace(start[2], v[2], 9)
        lateral = max(abs((rot(t).T @ diff[:2])[1]) for t in directions)
        n = max(1, int(np.ceil(max(dist / 0.154, lateral / 0.064, abs(diff[2]) / 0.234))))
        first = int((rot(start[2]).T @ diff[:2])[1] < 0.0)
        walk = Walk(
            r.m,
            start,
            v,
            upper=self.upper,
            load=r.load,
            load_side=r.side,
            step=max(0.0001, dist / (n - 0.01)),
            ang=0.235,
            first=first,
        )
        if np.dot(walk.q[0, 3:7], r.q[3:7]) < 0:
            walk.q[:, 3:7] *= -1
        if (
            np.max(abs(walk.q[0, 7:26] - r.q[7:26])) > 0.006
            or np.linalg.norm(r.q[:3] - walk.q[0, :3]) > 0.005
        ):
            r.move(walk.q[0], 0.64, r.phase)
        r.run(walk, r.phase)
        self.at = v
        self.length += dist
        if r.carrying:
            self.loaded += dist
        err = float(np.linalg.norm(r.footcenter - v[:2]))
        yaw = abs(angle(heading(r.d) - v[2]))
        self.log.append(
            dict(
                end_s=round(r.d.time, 5),
                phase=r.phase,
                pose=v.tolist(),
                steps=n + 1,
                error_m=err,
                yaw_error_rad=float(yaw),
                loaded=r.carrying,
            )
        )
        if err > 0.032 or yaw > 0.085:
            raise Fault(f"Walking error {err:.4f} {yaw:.3f}")
        # Quaternion signs are equivalent. Only align the reference representation.
        if np.cos(v[2] / 2) * r.q[3] + np.sin(v[2] / 2) * r.q[6] < 0:
            r.q = r.q.copy()
            r.q[3:7] *= -1
