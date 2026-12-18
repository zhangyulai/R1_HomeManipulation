"""New physical starts. Work in measured coordinates until scoring in the driver."""

from unittest.mock import patch
import numpy as np
from scipy.ndimage import distance_transform_edt
from v51 import revisit
from v51.semantics import SemanticMap
from v51.stream import Streaming
from v5.navigation import norm, bearing, across, unit
from whole_table.motion import angle
from autonomy.navigation import motion
from tasks.state_machine import Fault
from .layouts import reference


class Mission(Streaming, revisit.Revisit):
    def __init__(
        self,
        seed,
        order,
        net,
        pose,
        verbose=False,
        audit=False,
        archive=False,
        prior=None,
    ):
        selected = prior or reference(seed)
        with patch.object(revisit, "reference", lambda _: selected):
            super().__init__(seed, order, net, pose, verbose, audit, archive)
        self.s.limits.update(EXPLORE=480.0, NAV_SOURCE=230.0, SEARCH=220.0)
        self.transfers = []
        self.guarded_crossings = []
        cross = self.nav.crossing

        def guard(goal, heading):
            event = dict(
                start=self.r.d.time, loaded=bool(self.r.carrying), success=False
            )
            self.guarded_crossings.append(event)
            try:
                cross(goal, heading)
                event.update(
                    success=True,
                    predicted_clearance=self.nav.crossings[-1]["clearance_m"],
                )
            finally:
                event["end"] = self.r.d.time

        self.nav.crossing = guard
        self.hide_first = 0

    def locate(self):
        """Exhaust additional baselines on weak frames. No translation before confirmation."""
        r, n = self.r, self.nav
        for sector in range(6):
            if sector:
                n.turn([0, 2.0944, 4.1888, 5.236, 1.0472, 3.1416][sector])
            pose = r.q.copy()
            for yaw in [0.0, -0.57, 0.57]:
                q = pose.copy()
                q[20] = yaw * 0.68
                q[35:37] = [0.10 if sector < 3 else -0.12, 0.32 * yaw]
                r.move(q, 1.06 if yaw < 0.4 else 1.50, r.phase)
                r.hold(0.16, r.phase)
                f = self.vision.observe(r.d, "head", "relocalize")
                missing = len(self.attempts) < self.hide_first
                fit = None if missing else self.matcher.observe(f)
                self.attempts.append(
                    dict(t=round(r.d.time, 5), candidate=fit, missing=missing)
                )
                if not fit or fit["confidence"] < 0.31:
                    continue
                t = round(r.d.time, 5)
                self.registration = dict(fit, t=t, exposures=len(self.attempts))
                self.prior_grid, self.prior_furniture = revisit.memory(
                    n.grid, n.memory, self.folder, self.ref, self.registration
                )
                self.sem = SemanticMap(previous=self.prior_furniture)
                n.memory.recalled = True
                self.actions.append(dict(kind="relocalized", **self.registration))
                n.log("registered", self.registration)
                r.move(pose, 0.92, r.phase)
                self.scan("explore")
                return
            r.move(pose, 0.94, r.phase)
        raise Fault("no reliable global match after recovery sweep")

    def rail(self):
        """Learn the transverse band from historical RGB-D cart centres, never phase."""
        pts = revisit.into_local(
            np.array(self.ref["track"]), np.asarray(self.registration["xytheta"])
        )
        mid = pts.mean(axis=0)
        _, _, v = np.linalg.svd(pts - mid, full_matrices=False)
        normal = across(v[0])
        sources = self.sources()
        if normal @ (mid - np.mean([d["desk"][:2] for d in sources], axis=0)) < 0:
            normal = -normal
        right = -across(normal)
        line = float(np.median(pts @ normal))
        table = max(sources, key=lambda d: normal @ d["desk"][:2])
        face = np.array(table["desk"][:2]) - unit(table["yaw"]) * (
            table["desk"][3] * 0.5 + 0.72
        )
        goal = max(self.nav.target("goal"), key=lambda d: d["quality"])
        self.band = dict(
            line=line,
            normal=normal.tolist(),
            span=[float(min(pts @ right)), float(max(pts @ right))],
            samples=len(pts),
        )
        return normal, right, line, float(face @ right), float(right @ goal["desk"][:2])

    def transfer(self, goal, side, line):
        """Unloaded routing in a half-plane. Replan after each actual depth observation."""
        n, w = self.nav, self.walker
        grid = n.grid
        j, i = np.indices(grid.static.shape)
        signed = grid.xy(np.stack([i, j], axis=-1)) @ side - line
        for turn in range(30):
            at = w.at.copy()
            if norm(goal - at[:2]) < 0.07:
                return
            floor = min(0.65, max(0.40, at[:2] @ side - line - 0.05))
            dist = np.minimum(grid.distance, np.maximum(0.0, signed - floor + 0.34))
            dist[grid.static == 0] = np.minimum(0.37, dist[grid.static == 0])
            path = None
            with patch.object(grid, "distance", dist):
                for margin in (0.41, 0.36, 0.32, 0.29):
                    try:
                        path = grid.route(at[:2], goal, margin)
                        break
                    except Fault:
                        continue
                if path is None:
                    raise Fault("no observed route to staging area")
                # Prefer line-of-sight stretches. Keep shoulders clear of inside corners.
                candidates = []
                for k in range(len(path) - 1, 0, -1):
                    pt = path[k]
                    dx = pt - at[:2]
                    length = norm(dx)
                    if length > 1.40 or length < 0.04:
                        continue
                    gap = grid.clearance(np.linspace(at[:2], pt, 60))
                    minimum = min(margin, gap[0] - 0.014, gap[-1] - 0.014)
                    if min(gap) < max(0.26, minimum - 0.015) or gap[-1] < 0.28:
                        continue
                    if k < len(path) - 1 and length < 0.16:
                        continue
                    score = (
                        k * 0.07
                        + 1.15 * min(0.54, float(min(gap)))
                        + 0.8 * min(0.56, float(gap[-1]))
                    )
                    candidates.append((score, pt, bearing(dx)))
            if not candidates:
                raise Fault("no swept staging path")
            _, pt, yaw = max(candidates, key=lambda a: a[0])
            if abs(angle(yaw - at[2])) > 0.46:
                n.turn(yaw)
                self.scan("staging")
                at = w.at.copy()
                if min(grid.clearance(np.linspace(at[:2], pt, 52))) < 0.31:
                    continue
            target = np.r_[pt, yaw]
            if not n.sweep.transit(at, target):
                self.adjust(0, 0.22, "detour")
                if not n.sweep.transit(at, target):
                    n.retreat("swept volume", 0.155)
                    continue
            steps, velocity = motion(at, target)
            n.commit(path, (0, target, velocity, steps, None))
            self.scan("staging")
        raise Fault("staging route exhausted")

    def explore(self):
        n, w = self.nav, self.walker
        self.s.begin("EXPLORE")
        self.locate()
        if not self.sources() or not n.target("goal"):
            self.panorama()
        normal, right, line, x, landing = self.rail()
        side = w.at[:2] @ normal - line
        # Reach the kitchen before the first search, even from behind the receiver.
        if side > 0:
            candidates = []
            for y in [0.82, 0.75, 0.91, 0.69]:
                for off in np.arange(-0.39, 0.40, 0.065):
                    pt = (landing + off) * right + (line + y) * normal
                    clear = n.grid.clearance(pt)
                    if clear >= 0.36:
                        candidates.append(
                            (
                                min(0.54, clear) - abs(off) * 0.4 - abs(y - 0.84) * 0.5,
                                pt,
                            )
                        )
            if not candidates:
                raise Fault("no free return staging pose")
            stage = max(candidates, key=lambda item: item[0])[1]
            self.transfer(stage, normal, line)
            yaw = bearing(-normal)
            n.turn(yaw)
            self.scan("look_across")
            n.crossing(np.r_[x * right + (line - 1.02) * normal, yaw], yaw)
            self.transfers.append(
                dict(t=self.r.d.time, kind="empty_return", at=w.at.tolist())
            )
            self.scan("return_scan")
        elif abs(w.at[:2] @ right - x) > 1.45:
            targets = []
            for d in np.arange(0.90, 1.29, 0.08):
                for u in np.arange(-0.38, 0.32, 0.07):
                    pt = (x + u) * right + (line - d) * normal
                    clear = n.grid.clearance(pt)
                    if clear >= 0.38:
                        targets.append(
                            (min(0.59, clear) - 0.28 * abs(u) - 0.1 * abs(d - 1.06), pt)
                        )
            if targets:
                self.transfer(max(targets, key=lambda a: a[0])[1], -normal, -line)
        # Keep historical observations out of the current velocity fit.
        n.grid.track.clear()
        self.finish("relocalized and reached the kitchen side of the crossing")

    def run(self):
        row = super().run()
        row.update(
            band=getattr(self, "band", None),
            transfers=self.transfers,
            guarded_crossings=self.guarded_crossings,
            reference=self.ref["name"],
            hide_first=self.hide_first,
        )
        return row
