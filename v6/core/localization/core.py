"""R1 policy. Only local sensor frames enter the spatial decision layer."""

from unittest.mock import patch
import numpy as np
from v5 import mission as old
from v5.recovery import RecoveryMission
from v5.frontier import FrontierMission
from v5.navigation import bearing, unit, norm, across
from tasks.state_machine import Fault
from . import world, rooms
from .semantics import SemanticMap


class Base(RecoveryMission):
    def __init__(
        self, seed, order, net, pose, verbose=False, audit=False, archive=False
    ):
        reset = world.Reset(pose)
        with patch.object(old, "world", reset):
            super().__init__(seed, order, net, verbose, audit, archive)
        self.reset_pose = pose
        self.registration = None
        self.sem = SemanticMap()
        self.prior_grid = np.zeros_like(self.nav.grid.static)
        self.prior_furniture = []
        self.s.limits.update(EXPLORE=600.0, NAV_SOURCE=190.0, SEARCH=170.0)
        self.nav.collect = True
        self.atlas = None
        self.map_views = 0
        observe = self.nav.observe

        def sample(stage="local_map"):
            frame, seen = observe(stage)
            if stage not in ("traffic", "crossing", "place_scan"):
                self.sem.add(frame, float(self.r.d.time))
                if self.atlas is not None:
                    self.atlas.add(frame, float(self.r.d.time))
                self.map_views += 1
            return frame, seen

        self.nav.observe = sample

    def run(self):
        row = super().run()
        row.update(
            apartment_start=self.reset_pose.tolist(),
            design_id=self.seed % 10,
            design=rooms.layout_name(self.seed),
            registration=self.registration,
            frame="current_session",
            furniture=self.prior_furniture or self.sem.result(),
            new_furniture=self.sem.result(),
            changes=self.sem.changes(),
            map_views=self.map_views,
        )
        return row

    def panorama(self):
        n, r, w = self.nav, self.r, self.walker
        start = w.at.copy()
        self.scan("explore")
        for k in range(3):
            if k:
                n.turn(start[2] + k * (np.pi * 2 / 3))
            home = r.q.copy()
            for a in (-0.61, 0.61):
                self.sweep_view(a)
            r.move(home, 0.93, r.phase)
            self.scan("explore")
        n.turn(start[2])
        self.actions.append(dict(kind="panorama", at=start.tolist(), t=r.d.time))

    def adjust(self, yaw=0.0, pitch=0.09, stage="frontier"):
        r = self.r
        home = r.q.copy()
        q = home.copy()
        q[20] = yaw * 0.68
        q[35:37] = [pitch, 0.32 * yaw]
        r.move(q, 0.93, r.phase)
        r.hold(0.14, r.phase)
        self.scan(stage)
        r.move(home, 0.93, r.phase)

    def expand(self):
        t = self.r.d.time
        self.frontier_scan = dict(candidates=0)
        start = self.walker.at.copy()
        try:
            FrontierMission.advance(self)
        except Fault as e:
            if str(e) != "no observable frontier with a safe approach":
                raise
            self.baseline()

        self.actions[-1].update(t=t)
        self.panorama()
        self.actions[-2].update(end_s=self.r.d.time)

    def explore(self):
        self.s.begin("EXPLORE")
        self.panorama()
        self.nav.observe("explore")
        self.expand()
        self.finish("frontier explored")

    def baseline(self):
        # In a fully viewed patch distant frontiers can be unreachable in one step.
        # Pick a short baseline with a view towards unknown pixels.
        n = self.nav
        a = self.walker.at.copy()
        grid = n.grid
        j, i = np.nonzero(grid.static == 0)
        unknown = grid.xy(np.c_[i, j]) - a[:2]
        d = np.linalg.norm(unknown, axis=1)
        unknown = unknown[(d > 0.85) & (d < 3.65)]
        choices = []
        for yaw in np.arange(-np.pi, np.pi, 0.16):
            direct = unit(yaw)
            z = unknown @ direct
            active = (z > 0.6) & (abs(unknown @ across(direct)) < z * 0.5)
            for dist in (1.02, 0.83, 0.68, 0.52, 0.41):
                path = a[:2] + np.linspace(0.0, dist, 32)[:, None] * direct
                ix = grid.ij(path)
                if not (grid.static[ix[:, 1], ix[:, 0]] == 1).all():
                    continue
                if grid.clearance(path).min() < 0.46:
                    continue
                if (
                    grid.track
                    and np.linalg.norm(
                        np.array(grid.track)[:, 1:] - path[-1], axis=1
                    ).min()
                    < 1.1
                ):
                    continue
                if self.sources() and (grid.track or n.target("goal")):
                    forward = n.corridor()
                    if (
                        grid.track
                        and max(path @ forward)
                        > min(np.array(grid.track)[:, 1:] @ forward) - 0.81
                    ):
                        continue
                score = (
                    dist
                    + 0.002 * active.sum()
                    + 0.6 * min(0.9, float(grid.clearance(path[-1])))
                )
                choices.append(
                    (
                        score,
                        yaw,
                        path[-1],
                        unknown[active].mean(0) + a[:2] if np.any(active) else path[-1],
                    )
                )
                break
        for score, yaw, stop, target in sorted(choices, key=lambda x: -x[0])[:14]:
            facing = np.r_[a[:2], yaw]
            if not n.sweep.transit(self.walker.at, facing):
                continue
            n.turn(yaw)
            self.scan("frontier_check")
            path = np.array([a[:2], stop])
            if grid.clearance(np.linspace(*path, 32)).min() < 0.43:
                continue
            item = n.window(path, yaw)
            if item is None:
                continue
            self.actions.append(
                dict(
                    kind="frontier",
                    reason="unknown sector",
                    goal=item[1].tolist(),
                    frontier=target.tolist(),
                )
            )
            n.commit(path, item)
            grid.record(self.r.d.time, [])
            return
        raise Fault("no safe observation baseline")
