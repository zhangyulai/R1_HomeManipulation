"""Map-free R1 survey. Select additional views using only the live RGB-D map."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from v5.navigation import norm, unit
from v51.deeper import _Survey
from v51.entry import Interior
from v51.stream import Streaming

# Radial three-degree rays cover the camera's forward sector. The scoring mask
# below discounts regions obscured by closer occupied or unknown cells.
ANGLES = np.linspace(-np.pi, np.pi, 128, endpoint=False)
LENGTH = np.arange(0.04, 4.45, 0.045)
RAYS = (
    np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)[:, None, :]
    * LENGTH[None, :, None]
)


def visibility(grid, point, openings):
    ij = grid.ij(point + RAYS)
    j, i = ij[..., 1], ij[..., 0]
    status = grid.static[j, i]
    # Stop at the first measured obstacle. Count only the first metre of
    # unknown depth, and only if the ray crosses a traversable frontier.
    visible = np.logical_and.accumulate(status != 2, axis=1)
    unknown = status == 0
    valid = visible & unknown & (np.cumsum(unknown, axis=1) < 23)
    reachable = np.logical_or.accumulate(openings[j, i], axis=1)
    gains = (valid * reachable * np.maximum(0.7, LENGTH)).sum(axis=1)
    sectors = sum(np.roll(gains, k) for k in range(-14, 15))
    m = int(np.argmax(sectors))
    return float(sectors[m] * 0.045 * 2 * np.pi / len(ANGLES)), float(ANGLES[m])


def next_view(step, history):
    grid = step.grid
    base = step.w.at[:2]
    adjacent = distance_transform_edt(grid.static != 0) * grid.resolution
    openings = (grid.static == 1) & (adjacent < 0.18) & (grid.distance > 0.345)
    if not openings.any():
        return None
    choices = []
    for yaw in ANGLES[::5]:
        for reach in (1.02, 0.77, 0.51):
            target = base + reach * unit(yaw)
            if any(norm(target - p) < 0.46 for p in history):
                continue
            clearance = step.clear(base, target)
            if not clearance:
                continue
            gain, heading = visibility(grid, target, openings)
            score = gain + 0.16 * min(0.65, clearance) - 0.05 * reach
            if gain > 0.33:
                choices.append((score, target, heading, gain))
    return max(choices, key=lambda x: x[0]) if choices else None


class Explore(Streaming, Interior):
    """Re-evaluate frontier gain on arrival. A single controller for all layouts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.inspections = []
        self.initial_cells = int(np.count_nonzero(self.nav.grid.static))
        if self.initial_cells or self.nav.memory.recalled or len(self.atlas):
            raise ValueError("Expected an empty survey map")

    def survey_corner(self):
        # Reuse the application-specific worktop and door observations, then
        # check arbitrary floor frontiers without assuming any fixture type.
        super().survey_corner()
        step = _Survey(self, "lounge", 72)
        visited = [step.w.at[:2].copy()]
        for index in range(3):
            if not step.refresh():
                self.inspections.append(dict(stop="insufficient clearance or tracking"))
                return
            item = next_view(step, visited)
            if item is None:
                self.inspections.append(dict(stop="no promising accessible frontier"))
                return
            score, target, heading, area = item
            before = step.grid.static.copy()
            record = dict(
                t=float(self.r.d.time),
                start=visited[-1].tolist(),
                target=target.tolist(),
                heading=heading,
                estimated_m2=area,
            )
            self.inspections.append(record)
            print("FRONTIER VIEW", index, record, flush=True)
            if not step.move(target):
                record["stop"] = "sweep or gait window rejected"
                return
            visited.append(step.w.at[:2].copy())
            step.scan(heading)
            count = int(np.count_nonzero((before == 0) & (step.grid.static != 0)))
            record.update(end_s=float(self.r.d.time), new_cells=count)
            if count < 8:
                record["stop"] = "low measured gain"
                return

    def run(self):
        row = super().run()
        row.update(
            initial_cells=self.initial_cells,
            inspections=self.inspections,
            first_m2=getattr(self, "first_m2", None),
        )
        return row
