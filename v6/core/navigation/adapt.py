"""Update a unique delivery desk in an already aligned V5.1 home.

The controller receives only depth-derived desk observations, odometry and the
loaded map. The environment edits and perturbations live in adapt_test.py.
"""

from copy import deepcopy

import numpy as np

from controllers.locomotion import rot
from v5.navigation import across, unit
from tasks.state_machine import Fault
from v51.revisit import Revisit
from v51.stream import Streaming


class Receiver:
    """Two separated observations supersede an old receiver hypothesis.

    Corrections only affect the semantic navigation target. Ordinary live depth
    votes continue to control occupancy, including at the vacated footprint.
    """

    def __init__(self):
        self.previous = None
        self.views = []
        self.changes = []
        self.published = None

    def before(self, grid):
        if self.previous is None:
            targets = [d for d in grid.desks if d["kind"] == "goal"]
            if len(targets) == 1:
                self.previous = deepcopy(targets[0])

    def after(self, grid, measurements, t):
        if self.previous is None:
            return
        for desk in measurements:
            if desk["kind"] != "goal":
                continue
            x, y, z, length, width = desk["desk"]
            if not (0.88 < length < 1.10 and 0.49 < width < 0.66):
                continue
            if desk["confidence"] < 0.48 or desk["pixels"] < 140:
                continue
            here = np.array([x, y])
            peer = next(
                (
                    a
                    for a in self.views[::-1]
                    if t - a["t"] > 0.20
                    and np.linalg.norm(np.subtract(a["desk"][:2], here)) < 0.06
                ),
                None,
            )
            self.views.append(dict(t=float(t), **deepcopy(desk)))
            if not peer:
                continue
            updated = deepcopy(desk)
            point = (np.asarray(peer["desk"][:2]) + here) * 0.5
            updated["desk"][:2] = point.tolist()
            if self.published is None:
                self.published = self.previous
            prev = self.published["desk"][:2]
            shift = float(np.linalg.norm(point - prev))
            if shift >= 0.18:
                self.changes.append(
                    dict(
                        t=float(t),
                        exposures=[peer["t"], float(t)],
                        old=prev,
                        new=point.tolist(),
                        distance_m=shift,
                    )
                )
            self.published = updated
        if self.published is not None:
            grid.desks[:] = [d for d in grid.desks if d["kind"] != "goal"] + [
                deepcopy(self.published)
            ]
        else:
            grid.desks[:] = [d for d in grid.desks if d["kind"] != "goal"] + [
                deepcopy(self.previous)
            ]


class Adaptive(Streaming, Revisit):
    """Keep the inherited visual delivery, alternate-counter search and retreat."""

    def __init__(self, *args, prior_update=None, **kw):
        super().__init__(*args, **kw)
        if (
            prior_update
            and prior_update["atlas_sha256"] != self.ref["map_sha256"]["atlas.npz"]
        ):
            raise ValueError("receiver belongs to another apartment atlas")
        self.saved = prior_update
        self.applied = False
        self.receiver = Receiver()
        grid = self.nav.grid
        update = grid.update

        def measure(f, base, t):
            if self.saved is not None and self.registration and not self.applied:
                # Receiver overlay saved in the first map's coordinate frame.
                # Do not expose it until a fresh visual registration has succeeded.
                prior = self.reframe(self.saved["goal"], inverse=True)
                grid.desks[:] = [d for d in grid.desks if d["kind"] != "goal"] + [prior]
                for label, existing in list(self.nav.memory.landmarks.items()):
                    if existing["kind"] == "goal":
                        self.nav.memory.add(
                            t,
                            label,
                            existing["label"],
                            "goal",
                            prior["desk"][:3],
                            historical=True,
                            desk=prior,
                        )
                self.applied = True
            self.receiver.before(grid)
            visible, cart = update(f, base, t)
            self.receiver.after(grid, visible, t)
            return visible, cart

        grid.update = measure
        self.approaches = []
        crossing = self.nav.crossing

        def pass_to(goal, heading=None):
            # Before the loaded crossing, ensure that the destination *currently*
            # seen by the head camera is confirmed at two different times.
            planned = np.asarray(goal).copy()
            if self.r.carrying:
                began = float(self.r.d.time)
                if self.receiver.published is None:
                    for _ in range(12):
                        self.r.hold(0.54, self.r.phase)
                        self.nav.observe("traffic")
                        if self.receiver.published is not None:
                            break
                self.nav.wait += float(self.r.d.time) - began
                if self.receiver.published is None:
                    raise Fault(
                        "delivery table needs two measured views before crossing"
                    )
                # Relocate the requested crossing endpoint laterally with the new
                # desk, preserving the measured standoff from the traffic line.
                side = -across(unit(heading))
                delta = np.subtract(self.receiver.published["desk"][:2], planned[:2])
                goal = planned.copy()
                goal[:2] += side * (side @ delta)
            target = self.nav.target("goal")
            self.approaches.append(
                dict(
                    t=float(self.r.d.time),
                    planned=planned.tolist(),
                    reroute_m=float(np.linalg.norm(np.subtract(goal[:2], planned[:2]))),
                    crossing=np.asarray(goal).tolist(),
                    receiver=deepcopy(target),
                )
            )
            return crossing(goal, heading)

        self.nav.crossing = pass_to

    def reframe(self, desk, inverse=False):
        fit = np.asarray(self.registration["xytheta"])
        out = deepcopy(desk)
        pos = np.asarray(out["desk"][:2])
        if inverse:
            pos = rot(-fit[2]) @ (pos - fit[:2])
            out["yaw"] -= fit[2]
        else:
            pos = rot(fit[2]) @ pos + fit[:2]
            out["yaw"] += fit[2]
        out["desk"][:2] = pos.tolist()
        out["yaw"] = float(np.arctan2(np.sin(out["yaw"]), np.cos(out["yaw"])))
        return out

    def run(self):
        row = super().run()
        row["prior_applied"] = self.applied
        if row["success"] and self.receiver.published is not None:
            row["next_session"] = dict(
                atlas_sha256=self.ref["map_sha256"]["atlas.npz"],
                goal=self.reframe(self.receiver.published),
            )
        row["receiver"] = dict(
            historical=self.receiver.previous,
            measurements=self.receiver.views,
            current=self.receiver.published,
            changes=self.receiver.changes,
            approaches=self.approaches,
        )
        return row
