"""R1 autonomous delivery in an initially empty robot-centred map."""

from unittest.mock import patch
import numpy as np
from controllers.locomotion import REST, rot
from field import mission as legacy, packing
from field.mission import near
from tasks.state_machine import Fault
from v41 import mission as prior
from . import world, rooms
from .navigation import Routes, bearing, unit, across, norm
from .memory import Eyes
from .slam import Odometry


class Mission(prior.Mission):
    def __init__(self, seed, order, net, verbose=False, audit=False, archive=False):
        with patch.multiple(
            prior, objects=world, Routes=Routes, Eyes=Eyes, Odometry=Odometry
        ), patch.object(legacy, "layout", world.points):
            super().__init__(seed, order, net, verbose, audit, archive)
        self.nav.collect = archive
        self.s.limits.update(EXPLORE=215.0, NAV_GOAL=245.0, YIELD=113.0, SEARCH=120.0)
        self.actions = []

    def sweep_view(self, yaw):
        r = self.r
        q = r.q.copy()
        q[20] = yaw * 0.68
        q[35:37] = [0.10, 0.32 * yaw]
        r.move(q, 1.03 if yaw else 0.83, r.phase)
        r.hold(0.12, r.phase)
        self.scan("explore")

    def explore(self):
        n, w, r, s = self.nav, self.walker, self.r, self.s
        s.begin("EXPLORE")
        if n.memory.recalled:
            # A loaded map is a hypothesis. Do not move on a failed visual fix.
            for _ in range(3):
                self.vision.observe(r.d, "head", "relocalize")
                if not self.odom.map.lost:
                    break
                r.hold(0.36, r.phase)
            if self.odom.map.lost or norm(self.odom.stance[:2] - w.at[:2]) > 0.06:
                raise Fault("saved map registration failed")
            self.actions.append(dict(kind="relocalized", at=self.odom.stance.tolist()))
            self.scan("explore")
            if self.sources() and self.nav.target("goal"):
                self.finish("RGB-D relocalization in saved map")
                return
        self.scan("explore")
        # Three stationary double-support viewpoints with an overlapping
        # head/waist sweep cover all bearings regardless of the initial yaw.
        for sector in range(3):
            if sector:
                n.turn(2 * np.pi * sector / 3)
            home = r.q.copy()
            self.sweep_view(-0.61)
            self.sweep_view(0.61)
            r.move(home, 1.0, r.phase)
            self.scan("explore")
            self.actions.append(
                dict(
                    kind="panorama",
                    at=w.at.tolist(),
                    sources=len(self.sources()),
                    goals=len(n.target("goal")),
                    cart=len(n.grid.track),
                )
            )
        n.turn(0.0)
        self.scan("explore")
        # Seek a frontier when neither the destination nor moving traffic was
        # observable. Choose only a ray with observed free space.
        for _ in range(3):
            if self.sources() and n.corridor() is not None:
                break
            g = n.grid.frontier(w.at[:2], self.explored)
            self.explored.append(g[:2])
            self.actions.append(dict(kind="frontier", goal=g.tolist()))
            n.go(g)
            for a in (0.0, 2.15, -2.15):
                n.turn(g[2] + a)
                self.scan("explore")
        self.finish("panoramic search in initial stance frame")

    def forward_lane(self):
        r, s, n, w = self.r, self.s, self.nav, self.walker
        s.begin("NAV_GOAL")
        w.upper = r.q[r.body.iq[12:26]].copy()
        d = self.vision.frames["A"]
        dy = (rot(-d["yaw"]) @ (w.at[:2] - d["desk"][:2]))[1]
        n.walk(near(d, 0.472, dy))
        travel = n.corridor()
        if travel is None:
            raise Fault("no observed destination or cross traffic")
        side = -across(travel)
        yaw = bearing(travel)
        n.turn(yaw)
        n.observe("hall")
        leader = max(self.sources(), key=lambda k: travel @ k["desk"][:2])
        center = np.asarray(leader["desk"][:2])
        # Choose the free side of the observed worktop, projected into the
        # corridor basis. No apartment heading or measured hallway width.
        edge = unit(leader["yaw"])
        lateral = side @ (center - edge * (0.5 * leader["desk"][3] + 0.66))
        end = travel @ center + 0.5 * leader["desk"][4]
        for _ in range(6):
            if n.grid.track:
                line = travel @ np.array(n.grid.track[-1][1:])
                ahead = max(line - 1.09, end + 0.34)
            else:
                ahead = min(end + 0.55, travel @ w.at[:2] + 1.14)
            candidates = lateral + np.arange(-0.35, 0.36, 0.05)
            pts = candidates[:, None] * side + ahead * travel
            clear = n.grid.clearance(pts)
            p = pts[
                np.argmax(np.minimum(0.58, clear) - 0.30 * abs(candidates - lateral))
            ]
            n.go(np.r_[p, yaw])
            n.observe("lounge")
            if (
                n.grid.track
                and abs(travel @ (np.array(n.grid.track[-1][1:]) - w.at[:2]) - 1.1)
                < 0.27
            ):
                break
            if not n.grid.track:
                # Scan either side with the neck while the load stays still.
                h = r.q.copy()
                for a in [-0.37, 0.37]:
                    q = h.copy()
                    q[35:37] = [0.16, a]
                    r.move(q, 0.60, r.phase)
                    n.observe("traffic")
                r.move(h, 0.60, r.phase)
        if not n.grid.track:
            raise Fault("moving landmark not visible")
        self.vantage = w.at.copy()
        self.direction = travel
        self.finish("reached visible crossing")
        s.begin("YIELD")
        line = travel @ np.array(n.grid.track[-1][1:])
        goals = [d for d in n.target("goal") if travel @ d["desk"][:2] > line]
        if goals:
            aim = max(goals, key=lambda d: d["quality"])["desk"]
            x = side @ aim[:2]
            dest = max(
                line + 0.73, min(line + 0.85, travel @ aim[:2] - 0.5 * aim[4] - 0.65)
            )
        else:
            x = side @ w.at[:2]
            dest = line + 0.82
        self.actions.append(
            dict(
                kind="traffic",
                direction=travel.tolist(),
                goal_seen=bool(goals),
                t=float(r.d.time),
            )
        )
        n.crossing(np.r_[side * x + dest * travel, yaw], yaw)
        self.finish("passed visually measured moving obstacle")

    def deliver(self):
        old = packing.patches

        def usable(f, d, delivered):
            reach = {"apple": 0.382, "cup": 0.400}.get(self.r.prop, 0.42)
            return [a for a in old(f, d, delivered) if reach - a[2] >= 0.31 - 1e-6]

        self.legs[-1]["receiver_edge"] = "visible"
        with patch.object(packing, "patches", usable):
            packing.PackingMission.deliver(self)

    def return_trip(self):
        s, n, w = self.s, self.nav, self.walker
        s.begin("RETURN")
        w.upper = REST.copy()
        back = w.at[:2] - 0.46 * unit(w.at[2])
        n.walk(np.r_[back, w.at[2]])
        yaw = bearing(-self.direction)
        n.turn(yaw)
        self.finish("departure on observed sight line")
        s.begin("YIELD")
        n.crossing(np.r_[self.vantage[:2], yaw], yaw)
        self.finish("return through traffic")
        s.begin("RETURN")
        nearest = min(self.sources(), key=lambda d: norm(near(d)[:2] - w.at[:2]))
        n.turn(bearing(np.subtract(nearest["desk"][:2], w.at[:2])))
        self.scan("return_scan")
        self.finish("work surfaces reobserved")

    def run(self):
        row = super().run()
        n = self.nav
        row.update(
            design=rooms.layout_name(self.seed),
            design_id=self.seed % 5,
            actions=self.actions,
            semantic_events=n.memory.events,
            semantic_map=n.memory.landmarks,
            traffic_passes=n.crossings,
            mapped_m2=float(np.count_nonzero(n.grid.static) * n.grid.resolution**2),
            map_loaded=n.memory.recalled,
            frame="initial_stance",
            apartment_start=world.start(self.seed).tolist(),
        )
        return row
