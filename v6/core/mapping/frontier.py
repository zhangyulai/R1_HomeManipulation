"""Optional active mapping before the normal V5 delivery decisions."""

from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt

from tasks.state_machine import Fault
from .mission import Mission
from .navigation import bearing, norm


def approach(grid, base, frontier, known):
    """Stop on the observed side of a frontier, never walk onto the boundary."""
    delta = frontier[:2] - base[:2]
    length = norm(delta)
    # Use a single short, straight gait window. Fit its entire centreline
    # inside observed floor, with extra clearance from measured obstacles.
    reach = min(1.06, length - 0.22)
    if reach < 0.30:
        return None
    distance = np.linspace(0, reach, 1 + int(np.ceil(3 * reach / grid.resolution)))
    path = base[:2] + (distance / length)[:, None] * delta
    ij = grid.ij(path)
    floor = known[ij[:, 1], ij[:, 0]]
    clearance = grid.clearance(path)
    allowed = (floor >= 0.19) & (clearance >= 0.365)
    if grid.track:
        # Exclude the observed cart track even when the cart moved out of
        # sight. Crossing it belongs to the separate traffic controller.
        track = np.asarray(grid.track)[:, 1:3]
        gaps = np.linalg.norm(path[:, None] - track[None], axis=2)
        allowed &= gaps.min(axis=1) >= 0.90
    # Reject every endpoint beyond the first blocked cell.
    stops = np.flatnonzero(
        np.logical_and.accumulate(allowed)
        & (distance >= 0.30)
        & (clearance >= 0.43)
        & (floor >= 0.21)
    )
    if not len(stops):
        return None
    i = stops[-1]
    return np.r_[path[i], bearing(delta)], float(clearance[: i + 1].min())


class FrontierMission(Mission):
    """Add one independently measured excursion, also when the goal is visible."""

    def explore(self):
        # Let V5 perform its usual panoramic survey first. Expand the map at
        # the first route decision, or before an early finish on a recalled
        # map. Neither hook changes the result of the underlying decision.
        def after_scan(fn):
            def first(*args, **kwargs):
                if self.frontier_scan["status"] == "not_started":
                    self.expand()
                return fn(*args, **kwargs)

            return first

        with patch.object(
            self.nav, "corridor", after_scan(self.nav.corridor)
        ), patch.object(self, "finish", after_scan(self.finish)):
            super().explore()

    def advance(self):
        n, w, grid = self.nav, self.walker, self.nav.grid
        report = self.frontier_scan
        tried = list(self.explored)
        known = distance_transform_edt(grid.static == 1) * grid.resolution
        for _ in range(16):
            if self.odom.map.lost or norm(self.odom.stance[:2] - w.at[:2]) > 0.06:
                raise Fault("frontier localization uncertain")
            try:
                candidate = grid.frontier(self.odom.stance[:2], tried)
            except Fault:
                break
            tried.append(candidate[:2].copy())
            report["candidates"] += 1
            plan = approach(grid, w.at, candidate, known)
            if plan is None:
                continue
            facing = np.r_[w.at[:2], plan[0][2]]
            if not n.sweep.transit(w.at, facing):
                continue
            # Re-observe the floor and nearby obstacles after turning. A
            # newly obstructed target is discarded before any translation.
            n.turn(facing[2])
            self.scan("frontier_check")
            known = distance_transform_edt(grid.static == 1) * grid.resolution
            plan = approach(grid, w.at, candidate, known)
            if plan is None:
                continue
            if self.odom.map.lost or norm(self.odom.stance[:2] - w.at[:2]) > 0.06:
                raise Fault("frontier localization uncertain")
            goal, clearance = plan
            # A two-point path has only one DWA candidate. Keep the existing
            # stride, velocity and full-body sweep checks; allow no detour
            # through unobserved space during this optional stop.
            path = np.array([w.at[:2], goal[:2]])
            item = n.window(path, goal[2])
            if item is None:
                continue
            report.update(
                frontier=candidate.tolist(),
                goal=goal.tolist(),
                clearance_m=clearance,
                departure_s=float(self.r.d.time),
            )
            self.actions.append(
                dict(
                    kind="frontier",
                    reason="active mapping",
                    goal=goal.tolist(),
                    frontier=candidate.tolist(),
                    t=report["departure_s"],
                )
            )
            n.commit(path, item)
            grid.record(self.r.d.time, [])
            self.explored.append(candidate[:2].copy())
            return
        report["status"] = "blocked"
        raise Fault("no observable frontier with a safe approach")

    def expand(self):
        grid, r, stats = self.nav.grid, self.r, self.frontier_scan
        cell = grid.resolution**2
        start = self.odom.stance.copy()
        first_view = len(self.vision.events)
        stats.update(
            status="failed",
            start_s=float(r.d.time),
            before_pose=start.tolist(),
            before_m2=float(np.count_nonzero(grid.static) * cell),
        )
        try:
            self.advance()
            stats["arrival_s"] = float(r.d.time)
            if norm(self.odom.stance[:2] - start[:2]) < 0.20:
                raise Fault("insufficient measured frontier displacement")
            home = r.q.copy()
            # Keep both feet planted. Aim the neck left and right without
            # moving the arms or rotating the torso into unobserved space.
            for yaw in (-0.195, 0.195, 0.0):
                q = home.copy()
                if yaw:
                    q[35:37] = [0.10, yaw]
                r.move(q, 1.0 if yaw > 0 else 0.72, r.phase)
                r.hold(0.12, r.phase)
                self.scan("frontier")
            stats.update(status="completed", reason="active mapping")
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            stats["reason"] = str(exc)
            raise
        finally:
            stats.update(
                end_s=float(r.d.time),
                after_pose=self.odom.stance.tolist(),
                after_m2=float(np.count_nonzero(grid.static) * cell),
                walk_m=norm(self.odom.stance[:2] - start[:2]),
                views=len(self.vision.events) - first_view,
            )
            stats["gain_m2"] = stats["after_m2"] - stats["before_m2"]

    def run(self):
        self.frontier_scan = dict(
            status="not_started",
            reason=None,
            candidates=0,
            frontier=None,
            goal=None,
            before_pose=None,
            after_pose=None,
            before_m2=None,
            after_m2=None,
            gain_m2=None,
            walk_m=0.0,
            views=0,
            start_s=None,
            end_s=None,
        )
        row = super().run()
        row["frontier_scan"] = self.frontier_scan
        return row
