"""Use the opposite free edge of a crowded receiver after three deliveries."""

import numpy as np
from unittest.mock import patch
from controllers.locomotion import REST, rot
from field.navigation import NORTH, corner
from field import packing
from tasks.state_machine import Fault


class BothEdges(packing.PackingMission):
    def deliver(self):
        self.opposite = self.r.cycle >= 3
        self.legs[-1]["receiver_edge"] = "north" if self.opposite else "south"
        if not self.opposite:
            return super().deliver()
        # Express only the measured top in a new local coordinate frame. Its
        # physical pose, all payloads, and the safety tests remain unchanged.
        south = packing.patches

        def other(f, d, delivered):
            return south(f, dict(d, yaw=d["yaw"] - np.pi), delivered)

        with patch.object(packing, "patches", other):
            return super().deliver()

    def forward_lane(self):
        super().forward_lane()
        if not self.opposite:
            return
        n, r, s, w = self.nav, self.r, self.s, self.walker
        s.begin("NAV_GOAL")
        f, seen = n.observe("receiver_entry")
        goal = next((item for item in seen if item["kind"] == "goal"), None)
        if goal is None:
            goal = self.legs[-2].get("goal")
        if not goal:
            raise Fault("no receiving surface for perimeter route")
        self.entry = w.at.copy()
        self.frame = goal
        x, y = goal["desk"][:2]
        yaw = goal["yaw"]
        # Keep the route in the eastern lane, leaving a margin where
        # the aisle narrows. The east limit is a room prior. Project the
        # edge of the measured, potentially rotated tabletop into this lane.
        radius = (
            abs(np.cos(yaw)) * goal["desk"][3] * 0.5
            + abs(np.sin(yaw)) * goal["desk"][4] * 0.5
        )
        outside = x + radius
        lane = min(0.52, outside + 0.46)
        if lane - outside < 0.297:
            raise Fault("receiver aisle too narrow")
        self.legs[-1]["aisle"] = dict(
            side="east", x_m=float(lane), gap_m=float(lane - outside)
        )
        self.side_start = np.array([lane, y - 0.89])
        self.side_end = np.array([lane, y + 0.91])
        n.walk(np.r_[self.side_start, NORTH])
        n.observe("check_flank")
        n.walk(np.r_[self.side_end, NORTH])
        n.turn(yaw - NORTH)
        n.walk(np.r_[corner(goal, 0.0, 0.91), yaw - NORTH])
        self.finish("opposite edge reached")

    def return_trip(self):
        if not self.opposite:
            return super().return_trip()
        n, r, w, s = self.nav, self.r, self.walker, self.s
        s.begin("RETURN")
        w.upper = REST.copy()
        yaw = self.frame["yaw"]
        back = w.at[:2] - 0.34 * rot(w.at[2])[:, 0]
        n.walk(np.r_[back, w.at[2]])
        n.walk(np.r_[self.side_end, -NORTH])
        n.observe("check_flank")
        n.walk(np.r_[self.side_start, -NORTH])
        n.walk(np.r_[self.entry[:2], -NORTH])
        self.finish("returned to the same crossing")
        s.begin("YIELD")
        n.crossing(np.r_[self.vantage[:2], -NORTH], -NORTH)
        self.finish("return corridor clear")
        s.begin("RETURN")
        n.turn(-0.56)
        self.scan("return_scan")
        self.finish("rejoin work area")
