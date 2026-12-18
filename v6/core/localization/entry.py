"""Add an interior viewpoint where the existing map has sparse visual landmarks."""

from argparse import ArgumentParser
import numpy as np
from unittest.mock import patch
from .occlusion import Inspect, aim
from .deeper import _Survey
from . import survey
from scripts.safety import guard
from vision.yolo import Detector
from v5.navigation import norm, bearing, across, unit


class InteriorStep(_Survey):
    def clear(self, start, stop):
        # Short unloaded steps only. Always retain the original swept geometry,
        # velocity, ground visibility and live contact checks.
        path = np.linspace(start, stop, 56)
        ix = self.grid.ij(path)
        if (
            min(path @ self.normal) < self.limit
            or self.known[ix[:, 1], ix[:, 0]].min() < 0.20
        ):
            return 0.0
        dist = self.grid.clearance(path)
        if dist.min() < 0.372 or dist[-1] < 0.39:
            return 0.0
        return float(dist.min())


class Interior(Inspect):
    def survey_corner(self):
        step = InteriorStep(self, "lounge", 180)
        if not step.refresh():
            return
        center = np.asarray(self.legs[-1]["goal"]["desk"][:2])
        region = aim(step.grid, center, step.normal)
        super().survey_corner()
        if region is None or not step.refresh():
            return
        _, tangent, focus = region
        if tangent @ (step.w.at[:2] - center) < 1.20:
            return
        # Seek fresh baselines looking into the unknown sector. Stop if there
        # is no safe step improving distance to its previously observed edge.
        start = step.w.at[:2].copy()
        for k in range(5):
            base = step.w.at[:2]
            gap = norm(focus - base)
            if gap < 0.72:
                break
            delta = bearing(focus - base)
            self.adjust(0, -0.06, "frontier")
            if not step.turn(delta):
                break
            options = []
            for yaw in delta + np.arange(-1.22, 1.23, 0.06):
                for length in (0.83, 0.68, 0.52, 0.36, 0.23):
                    stop = base + length * unit(yaw)
                    c = step.clear(base, stop)
                    progress = gap - norm(focus - stop)
                    if c and progress > 0.13:
                        score = (
                            progress
                            + 1.10 * min(0.7, float(step.grid.clearance(stop)))
                            + 0.6 * c
                        )
                        options.append((score, stop))
            print("ENTRY", k, base, len(options), flush=True)
            if not options:
                break
            _, stop = max(options, key=lambda q: q[0])
            if not step.move(stop):
                break
        if norm(step.w.at[:2] - start) > 0.25:
            self.adjust(0.0, -0.07, "frontier")
            self.panorama()
        print("ENTRY DONE", step.w.at, flush=True)


if __name__ == "__main__":
    guard()
    p = ArgumentParser()
    p.add_argument("--seed", type=int, default=8513)
    a = p.parse_args()
    with patch.object(survey, "Survey", Interior):
        survey.build(a.seed, Detector(), False, "interior_" + str(a.seed))
