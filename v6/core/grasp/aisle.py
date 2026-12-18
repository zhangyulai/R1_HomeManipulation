"""Extended receiver route for long orders. Only invoked beyond item three."""

import hashlib
import numpy as np
from field.mission import Mission as Field
from field.navigation import NORTH, corner
from scripts.safety import inside
from tasks.state_machine import Fault
from .mission import Mission


def control(order):
    from .benchmark import signature

    value = signature()
    if len(order) <= 3:
        return Mission, value
    return (
        LongOrder,
        hashlib.sha256(
            value.encode() + inside("v41/aisle.py").read_bytes()
        ).hexdigest(),
    )


class LongOrder(Mission):
    def forward_lane(self):
        if not self.opposite:
            return super().forward_lane()
        Field.forward_lane(self)
        n, w = self.nav, self.walker
        self.s.begin("NAV_GOAL")
        _, seen = n.observe("receiver_entry")
        goal = next((item for item in seen if item["kind"] == "goal"), None)
        if not goal:
            raise Fault("receiving surface lost at crossing")
        self.frame = goal
        self.entry = w.at.copy()
        x, y, _, width, depth = goal["desk"]
        yaw = goal["yaw"]
        edge = x + 0.5 * (abs(np.cos(yaw)) * width + abs(np.sin(yaw)) * depth)
        # Empty elbow protrudes more than the folded load on its side.
        # Estimate lateral clearance up to seated furniture height from
        # oriented collision bounds at the actual carrying posture.
        centres, axes = n.sweep.fk(self.r.q)
        radii = np.einsum("kij,kj->ki", np.abs(axes), n.sweep.half)
        below = centres[:, 2] - radii[:, 2] < 1.02
        extent = float(np.max((centres[:, 0] + radii[:, 0])[below]) - self.r.q[0])
        # Refine the nominal right boundary with the nearest observed points
        # beside the receiver. Never widen based on unobserved space.
        p = n.sweep.cloud
        near = (
            (p[:, 0] > edge + 0.38)
            & (abs(p[:, 1] - y) < 0.51)
            & (p[:, 2] > 0.32)
            & (p[:, 2] < 1.12)
        )
        wall = (
            min(0.92, float(np.percentile(p[near, 0], 2))) if near.sum() > 20 else 0.92
        )
        margin = max(0.40 if self.r.side == "right" else 0.46, extent + 0.055)
        lane = min(wall - margin, edge + 0.46)
        self.legs[-1]["aisle"] = dict(
            side="east",
            x_m=float(lane),
            gap_m=float(lane - edge),
            extent_m=extent,
            wall_m=wall,
            returns=int(near.sum()),
        )
        if lane - edge < (0.285 if self.r.side == "left" else 0.305):
            raise Fault("insufficient clearance between table and seating")
        self.side_start = np.array([lane, y - 0.89])
        self.side_end = np.array([lane, y + 0.91])
        n.walk(np.r_[self.side_start, NORTH])
        n.observe("check_flank")
        n.walk(np.r_[self.side_end, NORTH])
        n.turn(yaw - NORTH)
        n.walk(np.r_[corner(goal, 0.0, 0.91), yaw - NORTH])
        self.finish("opposite edge reached")
