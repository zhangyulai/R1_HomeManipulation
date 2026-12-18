"""Route to a valuable distant frontier if a nearby observation pose is unavailable."""

from unittest.mock import patch
import numpy as np
from scipy.ndimage import distance_transform_edt, label

from tasks.state_machine import Fault
from v5.navigation import norm
from v51.deeper import _Survey
from .explore import Explore, visibility


def plan(step):
    grid = step.grid
    base = step.w.at[:2]
    j, i = np.indices(grid.static.shape)
    positions = grid.xy(np.stack((i, j), axis=-1))
    # Keep a connected, observed corridor on the current side of traffic.
    floor = (
        (grid.distance >= 0.44)
        & (step.known >= 0.21)
        & (positions @ step.normal >= step.limit)
    )
    regions, _ = label(floor)
    current = regions[tuple(grid.ij(base)[::-1])]
    if not current:
        return None
    accessible = regions == current
    candidates = positions[
        accessible & (grid.distance >= 0.49) & (i % 2 == 0) & (j % 3 == 0)
    ]
    boundary = distance_transform_edt(grid.static != 0) * grid.resolution
    openings = (grid.static == 1) & (boundary < 0.18) & (grid.distance > 0.345)
    estimates = []
    for point in candidates:
        length = norm(point - base)
        if length < 0.65 or length > 5.2:
            continue
        gain, heading = visibility(grid, point, openings)
        if gain > 0.51:
            score = (
                gain - 0.084 * length + 0.35 * min(0.8, float(grid.clearance(point)))
            )
            estimates.append((score, point, heading, gain))
    if not estimates:
        return None
    dist = np.where(accessible, grid.distance, 0.0)
    for score, point, heading, gain in sorted(estimates, key=lambda x: -x[0])[:12]:
        try:
            with patch.object(grid, "distance", dist):
                path = grid.route(base, point, 0.44)
        except Fault:
            continue
        if len(path) > 115:
            continue
        # The unconstrained eight-neighbour raster path is only a proposal.
        # Require continuous, collision-screened gait chords in observed floor.
        waypoints = []
        start = 0
        while start < len(path) - 1:
            options = []
            for index in range(start + 1, len(path)):
                chord = norm(path[index] - path[start])
                if not 0.155 <= chord <= 1.12:
                    continue
                if index < len(path) - 1 and norm(path[index] - point) < 0.16:
                    continue
                c = step.clear(path[start], path[index])
                if c:
                    quality = (
                        index * 0.07
                        + 0.45 * min(0.75, c)
                        + 0.75 * min(0.75, float(grid.clearance(path[index])))
                    )
                    options.append((quality, index))
            if not options:
                break
            start = max(options)[1]
            waypoints.append(path[start].copy())
        if start == len(path) - 1:
            return dict(
                estimate_m2=gain,
                heading=heading,
                waypoints=[p.tolist() for p in waypoints],
            )
    return None


class Detour(Explore):
    """A supplementary run with a longer route for occluded sectors."""

    def survey_corner(self):
        super().survey_corner()
        step = _Survey(self, "lounge", 155)
        record = dict(t=float(self.r.d.time), kind="detour")
        self.inspections.append(record)
        if not step.refresh():
            record["stop"] = "tracking or clearance"
            return
        proposal = plan(step)
        if proposal is None:
            record["stop"] = "no promising reachable sector"
            return
        record.update(proposal, committed=0)
        print("DETOUR", record, flush=True)
        before = step.grid.static.copy()
        self.walker.tuck()
        for point in record["waypoints"]:
            if not step.move(np.asarray(point)):
                record["stop"] = "fresh depth or gait window rejected"
                break
            record["committed"] += 1
        if record["committed"]:
            step.scan(record["heading"])
            if (
                self.nav.sweep.waist()
                and step.refresh()
                and self.r.d.time + 40 < step.deadline
            ):
                self.adjust(0.0, -0.07, "frontier")
                self.panorama()
        record.update(
            end_s=float(self.r.d.time),
            new_cells=int(np.count_nonzero((before == 0) & (step.grid.static != 0))),
        )
