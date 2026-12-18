"""Search, deliver and remember the released can in the survey atlas.

No scenario key or spawn coordinates enter this policy. A record guides the
first visit. Current RGB-D is required to authorize grasping and placement.
"""

from copy import deepcopy
from unittest.mock import patch
import numpy as np

from controllers.locomotion import rot
from field.mission import near
from tasks.state_machine import Fault
from v5.navigation import bearing, norm
from v51.revisit import into_local
from v52.retry import Replan
from v53.find import Search


def remember(row, previous=None):
    """Persist only successful, reobserved deliveries. Never store simulator poses."""
    if not row["success"] or (row.get("physics") and not row["physics"]["success"]):
        return previous
    fit = row["registration"]["xytheta"]
    frame = max(
        i
        for i, event in enumerate(row["observations"])
        if event["stage"] == "after_release"
    )
    seen = row["observations"][frame]
    hit = next(h for h in seen["objects"] if h["label"] == "can")
    xyz = hit["xyz"]
    xy = rot(fit[2]) @ xyz[:2] + fit[:2]
    return dict(
        version=(previous["version"] if previous else 0) + 1,
        label=hit["label"],
        frame=frame,
        xyz=[*xy.tolist(), xyz[2]],
        origin="after_release",
        coordinates="first survey",
        reference=row["reference"],
        detector=hit["source"],
    )


def witness(frame, point, desk):
    """Measure a bare patch at the remembered location, including the can footprint."""
    pixel = frame.project(np.asarray(point))
    if (
        not np.isfinite(pixel).all()
        or (pixel < 0).any()
        or (pixel >= frame.depth.shape[::-1]).any()
    ):
        return 0
    u, v = np.round(pixel).astype(int)
    h, w = frame.depth.shape
    y, x = np.mgrid[
        max(0, v - 115) : min(h, v + 115) : 2, max(0, u - 115) : min(w, u + 115) : 2
    ]
    points = frame.world(y.ravel(), x.ravel())
    near_disk = np.linalg.norm(points[:, :2] - point[:2], axis=1) < 0.026
    return int(
        np.count_nonzero(near_disk & (abs(points[:, 2] - desk["desk"][2]) < 0.005))
    )


class Delivery(Search):
    def run(self):
        self.stops, self.queue, self.images = [], [], {}
        self.found, self.preferred = None, None
        self.history = []
        self.previous = getattr(self, "previous", None)
        # Reuse the complete physical delivery controller and all original guards.
        row = Replan.run(self)
        row.update(
            stops=self.stops,
            queue=self.queue,
            found=self.found,
            previous=self.previous,
            belief_events=self.history,
            crossings=self.guarded_crossings,
        )
        return row

    def recall(self, options):
        prev = self.previous
        if (
            not prev
            or prev["label"] != self.vision.label
            or prev["reference"] != self.ref["name"]
        ):
            return
        xyz = prev["xyz"]
        local = into_local(xyz[:2], np.asarray(self.registration["xytheta"]))
        self.estimate = [*local.tolist(), xyz[2]]
        # Match in each support's own axes. Avoid assigning an outlying point
        # to the nearest table in an unrelated part of the house.
        hits = []
        for j, d in enumerate(options):
            b = d["desk"]
            delta = rot(-d["yaw"]) @ (local - b[:2])
            if np.all(np.abs(delta) < np.array(b[3:]) / 2 + 0.03):
                hits.append(j)
        if len(hits) == 1:
            self.preferred = options[hits[0]]
            self.history.append(
                dict(
                    action="consult",
                    local=self.estimate,
                    table=hits[0],
                    version=prev["version"],
                )
            )

    def back_across(self):
        """Observe cart velocity on the reverse leg, whether carrying or empty."""
        n, w, s = self.nav, self.walker, self.s
        normal, right, line, x, landing = self.rail()
        yaw = bearing(-normal)
        stage = landing * right + (line + 0.84) * normal
        n.go(np.r_[stage, yaw])
        self.scan("look_across")
        self.finish("return staging on the lounge side")
        s.begin("YIELD")
        n.crossing(np.r_[x * right + (line - 1.02) * normal, yaw], yaw)
        self.finish("return through measured cart gap")
        s.begin("NAV_GOAL" if self.r.carrying else "NAV_SOURCE")
        self.scan("return_scan")

    def search(self):
        s, n, w, v = self.s, self.nav, self.walker, self.vision
        options = self.options()
        self.queue = deepcopy(options)
        self.recall(options)
        lounge = False
        while options:
            j = min(
                range(len(options)),
                key=lambda k: (
                    options[k] is not self.preferred,
                    (options[k]["region"] == "living") != lounge,
                    norm(near(options[k])[:2] - w.at[:2]),
                ),
            )
            d = options.pop(j)
            prior = d is self.preferred
            s.begin("NAV_SOURCE")
            if self.stops:
                w.tuck()
            if lounge != (d["region"] == "living"):
                if lounge:
                    self.back_across()
                else:
                    self.cross_to_lounge()
                lounge = not lounge
            n.go(near(d))
            self.finish("walked to mapped surface")
            s.begin("SEARCH")
            d, hits, hit = self.scan_face(d)
            stop = self.stops[-1]
            if prior:
                points = witness(self.images[stop["frame"]], self.estimate, d)
                delta = norm(np.subtract(hit["xyz"], self.estimate)) if hit else None
                action = (
                    ("confirmed" if delta < 0.045 else "shifted")
                    if hit
                    else ("stale" if points >= 12 else "unconfirmed")
                )
                self.history.append(
                    dict(
                        action=action,
                        frame=stop["frame"],
                        bare_samples=points,
                        delta_m=delta,
                    )
                )
            self.legs[-1]["visited"].append(d["desk"][:2])
            self.finish("inspect live RGB-D")
            if hit:
                self.history.append(dict(action="acquired", frame=stop["frame"]))
                v.hit = hit
                self.legs[-1].update(source=d, survey=hit)
                self.found = dict(stop, hit=hit)
                return self.approach(v.choose(self.m, hits))
        raise Fault("can unseen on all mapped surfaces")

    def forward_lane(self):
        if self.found["region"] != "living":
            return super().forward_lane()
        r, n, w, s = self.r, self.nav, self.walker, self.s
        s.begin("NAV_GOAL")
        w.upper = r.q[r.body.iq[12:26]].copy()
        d = self.vision.frames["A"]
        dy = (rot(-d["yaw"]) @ (w.at[:2] - d["desk"][:2]))[1]
        n.walk(near(d, 0.49, dy))
        self.back_across()
        self.receiver = min(self.sources(), key=lambda q: norm(near(q)[:2] - w.at[:2]))
        n.go(near(self.receiver, 0.60))
        self.finish("approached kitchen counter for placement")

    def deliver(self):
        if self.found["region"] != "living":
            return super().deliver()
        # Existing placement works in long-edge coordinates. Convert only a
        # newly observed matching kitchen worktop, with no known drop point.
        observe = self.nav.observe

        def observe_goal(stage="local_map"):
            frame, seen = observe(stage)
            if stage != "place_scan":
                return frame, seen
            now = []
            for d in seen:
                b = d["desk"]
                if (
                    d["kind"] == "source"
                    and norm(np.subtract(b[:2], self.receiver["desk"][:2])) < 0.22
                ):
                    now.append(
                        dict(
                            d,
                            kind="goal",
                            yaw=d["yaw"] - np.pi / 2,
                            desk=[*b[:3], b[4], b[3]],
                        )
                    )
            return frame, now

        with patch.object(self.nav, "observe", observe_goal):
            return super().deliver()
