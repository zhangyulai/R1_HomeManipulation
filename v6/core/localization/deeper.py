"""Optional short survey paths in the robot's measured, local map."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from autonomy.navigation import motion
from v5.navigation import across, bearing, norm, unit
from whole_table.motion import angle


class _Survey:
    def __init__(self, task, zone, budget):
        self.task = task
        self.zone = zone
        self.n, self.w, self.r = task.nav, task.walker, task.r
        self.grid = self.n.grid
        self.deadline = self.r.d.time + budget

    def refresh(self):
        """Keep the entire observed swept traffic lane on the far side of the robot."""
        self.known = distance_transform_edt(self.grid.static == 1) * self.grid.resolution
        if (
            self.r.carrying
            or self.task.odom.map.lost
            or norm(self.task.odom.stance[:2] - self.w.at[:2]) > 0.055
            or len(self.grid.track) < 2
        ):
            return False
        xy = np.asarray(self.grid.track)[:, 1:3]
        _, s, v = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)
        if s[0] < 0.22 or s[1] > 0.16 * s[0]:
            return False
        self.normal = v[-1]
        if self.normal @ (self.w.at[:2] - xy.mean(axis=0)) < 0:
            self.normal *= -1
        self.limit = float(np.max(xy @ self.normal)) + 0.705
        return self.normal @ self.w.at[:2] >= self.limit

    def clear(self, start, stop):
        """Check a straight gait corridor, including the approach and braking stance."""
        path = np.linspace(start, stop, 1 + int(np.ceil(norm(stop - start) / 0.022)))
        if (path @ self.normal).min() < self.limit:
            return 0.0
        ix = self.grid.ij(path)
        if self.known[ix[:, 1], ix[:, 0]].min() < 0.21:
            return 0.0
        clearance = self.grid.clearance(path)
        if clearance.min() < 0.44 or clearance[-1] < 0.475:
            return 0.0
        return float(clearance.min())

    def turn(self, yaw):
        a = self.w.at
        pose = np.r_[a[:2], yaw]
        if not self.n.sweep.transit(a, pose):
            return False
        if abs(angle(yaw - a[2])) > 0.025:
            if self.r.d.time + 3.0 + 0.5 * motion(a, pose)[0] > self.deadline:
                return False
            self.n.turn(yaw)
        self.n.observe("frontier_check")
        return self.refresh()

    def move(self, stop):
        """No bypass or unknown-space fallback. Check again at every double support."""
        a = self.w.at[:2].copy()
        if norm(stop - a) < 0.15 or not self.clear(a, stop):
            return False
        yaw = bearing(stop - a)
        count = int(np.ceil(norm(stop - a) / 1.18))
        if not self.turn(yaw):
            return False
        for p in np.linspace(a, stop, count + 1)[1:]:
            start = self.w.at[:2]
            if not self.clear(start, p):
                return False
            path = np.array([start, p])
            item = self.n.window(path, yaw)
            if item is None or self.r.d.time + 3.0 + 0.5 * item[3] > self.deadline:
                return False
            # A two-point window cannot choose a shortcut or intermediate
            # sidestep. The controller also checks the full-body sweep.
            stamp = self.r.d.time
            note = dict(
                kind="frontier",
                zone=self.zone,
                t=float(stamp),
                goal=item[1].tolist(),
                end_s=float(stamp),
                reason="worktop gap" if self.zone == "kitchen" else "receiver flank",
            )
            self.task.actions.append(note)
            try:
                self.n.commit(path, item)
                self.grid.record(self.r.d.time, [])
                self.n.observe("frontier")
            finally:
                note["end_s"] = float(self.r.d.time)
            if not self.refresh():
                return False
        return True

    def scan(self, yaw):
        """Take overlapping looks across the occluded region, then restore the resting pose."""
        note = self.task.actions[-1]
        try:
            if not self.turn(yaw):
                return
            if self.n.sweep.waist():
                for offset in (-0.55, 0.55):
                    if self.r.d.time + 2.2 > self.deadline:
                        break
                    self.task.adjust(offset, pitch=0.02, stage="frontier")
        finally:
            note["end_s"] = float(self.r.d.time)

    def kitchen(self, desks):
        """Look between the inner ends of a pair of parallel worktops."""
        a, b = desks
        normal = unit(a["yaw"])
        if abs(normal @ unit(b["yaw"])) < 0.87:
            return
        pa, pb = (np.asarray(d["desk"][:2]) for d in desks)
        axis = pb - pa
        if norm(axis) < 0.8:
            return
        axis /= norm(axis)
        into = across(axis)
        if into @ (pa - self.w.at[:2]) < 0:
            into = -into
        if abs(into @ normal) < 0.9:
            return
        near = pa + 0.5 * a["desk"][4] * axis
        far = pb - 0.5 * b["desk"][4] * axis
        if (far - near) @ axis < 0.35:
            return
        gap = (near + far) * 0.5
        width = 0.5 * max(a["desk"][3], b["desk"][3])
        # Stay outside the slot: the two grippers must not squeeze between
        # adjacent counters. Prefer a clear sight line through its centre.
        options = []
        start = self.w.at[:2]
        for back in (0.28, 0.36, 0.48, 0.61, 0.75):
            for shift in (0.0, -0.10, 0.10):
                stop = gap - (back + width) * into + shift * axis
                if norm(stop - start) < 0.30:
                    continue
                clear = self.clear(start, stop)
                if clear:
                    options.append((min(clear, 0.6) - back - 0.8 * abs(shift), stop))
        if not options:
            return
        stop = max(options, key=lambda pair: pair[0])[1]
        if self.move(stop):
            self.scan(bearing(gap - stop))

    def lounge(self, desk):
        """Reach the open flank, continue beside the table, then look behind it."""
        start = self.w.at[:2].copy()
        x, y, _, width, depth = desk["desk"]
        center = np.array([x, y])
        side = unit(desk["yaw"])
        forward = across(side)
        if forward @ (center - start) < 0:
            forward = -forward
        # Keep the first leg on the near side. A narrow lane between
        # the moving cart and the tabletop is not an observation pose.
        gap = forward @ (center - start)
        if not 0.5 < gap < 1.7:
            return
        j, i = np.nonzero(self.grid.static == 0)
        unknown = self.grid.xy(np.c_[i, j]) - center
        options = []
        for sign in (1, -1):
            out = sign * side
            # A detour around the open flank can expose hidden floor on
            # the opposite side from beyond the far edge of the table.
            lateral = unknown @ out
            ahead = unknown @ forward
            gain = np.count_nonzero(
                (lateral < -0.9) & (lateral > -4.2) & (ahead > -1.8) & (ahead < 1.85)
            )
            for extra in (0.72, 0.85, 0.61, 1.01, 0.53):
                flank = center + (width * 0.5 + extra) * out
                for near in (gap, gap - 0.11, gap + 0.09):
                    p = flank - near * forward
                    c = self.clear(start, p)
                    if not c or norm(p - start) < 0.25:
                        continue
                    options.append((c, [p]))
                    for beyond in (0.84, 1.02, 0.68, 0.58):
                        q = flank + (depth * 0.5 + beyond) * forward
                        d = self.clear(p, q)
                        if not d:
                            continue
                        cost = c + d + min(1.0, gain * self.grid.resolution**2 / 4.0)
                        options.append((2 + cost, [p, q]))
                        for across_by in (0.38, 0.10, -0.16):
                            end = (
                                center
                                - (width * 0.5 + across_by) * out
                                + (depth * 0.5 + beyond + 0.34) * forward
                            )
                            e = self.clear(q, end)
                            if e:
                                options.append((5 + cost + e + 0.35 * across_by, [p, q, end]))
        if not options:
            return
        route = max(options, key=lambda pair: pair[0])[1]
        for stop in route:
            if not self.move(stop):
                return
        # Face along the continuation of the last observed corridor. In
        # particular do not round an unobserved corner to see behind it.
        self.scan(self.w.at[2])


def extend(task, zone):
    """Optional survey; a failed safety screen leaves normal delivery in control."""
    if zone not in ("kitchen", "lounge"):
        raise ValueError("Expected kitchen or lounge")
    spent = sum(
        a["end_s"] - a["t"]
        for a in task.actions
        if a.get("zone") == "kitchen" and a.get("kind") == "frontier"
    )
    budget = 45.0 if zone == "kitchen" else min(68.0, 100.0 - spent)
    survey = _Survey(task, zone, budget)
    if not survey.refresh():
        return
    if zone == "kitchen":
        desks = task.sources()
        if len(desks) == 2:
            survey.kitchen(desks)
    else:
        goals = task.nav.target("goal")
        if goals:
            nearest = min(goals, key=lambda d: norm(task.walker.at[:2] - d["desk"][:2]))
            survey.lounge(nearest)
