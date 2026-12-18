"""Opt-in alternate lane for a crowded B table. Retain all contact stops."""

import numpy as np
from field.navigation import corner, NORTH
from tasks.state_machine import Fault
from .aisle import LongOrder


class Narrow(LongOrder):
    def forward_lane(self):
        try:
            return super().forward_lane()
        except Fault as exc:
            if str(exc) != "insufficient clearance between table and seating":
                raise
        # Only recover a clearance rejection at the entrance, before moving.
        # Any motion failure, unobserved desk or physical contact is terminal.
        n = self.nav
        g = self.frame
        a = self.legs[-1]["aisle"]
        y = g["desk"][1]
        edge = a["x_m"] - a["gap_m"]
        right = self.r.side == "right"
        margin = min(0.40 if right else 0.46, a["extent_m"] + 0.095)
        lane = min(a["wall_m"] - margin, edge + 0.46)
        if (
            a["returns"] <= 20
            or margin < a["extent_m"]
            or lane - edge < (0.273 if not right else 0.305)
        ):
            raise Fault("no alternate measured clearance")
        a.update(initial_lane_m=a["x_m"], x_m=lane, gap_m=lane - edge, adjusted=True)
        self.side_start = np.array([lane, y - 0.89])
        self.side_end = np.array([lane, y + 0.91])
        n.walk(np.r_[self.side_start, NORTH])
        n.observe("check_flank")
        n.walk(np.r_[self.side_end, NORTH])
        n.turn(g["yaw"] - NORTH)
        n.walk(np.r_[corner(g, 0.0, 0.91), g["yaw"] - NORTH])
        self.finish("opposite edge reached")
