"""Separate, explicitly non-blind remapping campaign after the initial surveys.

A continuous safe stance can project onto a raster cell just outside a lane.
Move into measured free space before planning a long survey. Do not approach
foliage through a largely unknown cell merely to improve a distant view.
"""

from argparse import ArgumentParser
from unittest.mock import patch
import cv2
import numpy as np
from v51.entry import InteriorStep
from v51.deeper import _Survey
from v52.explore_standoff import Standoff
from .clearance import shoulder_margin
from .homes import path, read_json, write, require, digest, guard, release
from . import lock, survey

old_corner = Standoff.survey_corner


def room(self):
    step = _Survey(self, "lounge", 125)
    if step.refresh():
        n = step.normal.copy()
        p = step.w.at[:2].copy()
        grid = step.grid
        center = grid.xy(grid.ij(p))
        if n @ p >= step.limit and n @ center < step.limit:
            trace = dict(
                kind="reenter",
                t=float(self.r.d.time),
                moves=0,
                stance_margin=float(n @ p - step.limit),
                cell_margin=float(n @ center - step.limit),
            )
            self.inspections.append(trace)
            # Leave the ambiguous cell. Check the new view and the new lane
            # normal in double support before taking any further step.
            for reach in (0.28, 0.35, 0.43):
                dest = p + reach * n
                if step.clear(p, dest) and step.move(dest):
                    trace["moves"] += 1
                    self.panorama()
                    break
            if trace["moves"] and step.refresh():
                # A route away from the measured rail may become accessible.
                # Reuse the same measured swept-corridor planner at each stop.
                from v52.explore_detour import plan

                proposal = plan(step)
                if proposal:
                    self.walker.tuck()
                    for point in proposal["waypoints"]:
                        if not step.move(np.asarray(point)):
                            break
                        trace["moves"] += 1
                    if trace["moves"] > 1:
                        step.scan(proposal["heading"])
                        self.panorama()
            trace["end_s"] = float(self.r.d.time)

    # Bound the total additional step towards the sparsely measured interior.
    # The main sweep and detours remain free to move along known aisles.
    def short(step, start, stop):
        if not hasattr(step, "origin"):
            step.origin = start.copy()
        if np.linalg.norm(stop - step.origin) > 0.27:
            return 0.0
        return shoulder_margin(step, start, stop)

    with patch.object(InteriorStep, "clear", short):
        return old_corner(self)


def protocol():
    spec = lock.lock()
    p = dict(
        original=lock.canonical(spec),
        source={k: digest(k) for k in ("v54/clearance.py", "v54/recheck.py")},
        homes=spec["homes"],
        mode="All first-visit seeds and initial conditions repeated with more clearance. Never replace the maps used for independent delivery tests.",
    )
    f = path("recheck_plan")
    if not f.exists():
        write(f, p)
    require(p == read_json(f), "changed recheck protocol")
    return p


def one(h, sig):
    key = "again_" + str(h["index"])
    if not path(key).exists():
        with patch.object(Standoff, "survey_corner", room):
            survey.run(h, lock.NET, key, signature=sig)
        release()
    r = read_json(path(key))
    require(r["signature"] == sig and r["home"] == h, "wrong run")
    return key, r["success"], r["assessment"], r["coverage"]["free_recall"]


if __name__ == "__main__":
    guard()
    parser = ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--members",
        nargs="+",
        type=int,
        choices=range(10),
        default=[3, 9, 4, 8, 1, 0, 2, 5, 6, 7],
    )
    args = parser.parse_args()
    p = protocol()
    lock.execute(
        [(p["homes"][i], lock.canonical(p)) for i in args.members], args.workers, one
    )
    require(p == protocol(), "protocol changed")
