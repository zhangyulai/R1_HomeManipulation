"""Investigate large occluded sectors behind a visually measured receiving table."""

from unittest.mock import patch
import argparse
import numpy as np
from scipy.ndimage import distance_transform_edt
from . import survey
from .extended import Extended
from .deeper import _Survey
from v5.navigation import across, norm, bearing
from vision.yolo import Detector
from scripts.safety import guard


def aim(grid, center, forward):
    delta = across(forward)
    j, i = np.nonzero(grid.static == 0)
    cloud = grid.xy(np.c_[i, j]) - center
    sides = []
    for sign in (1, -1):
        tangent = sign * delta
        local = cloud[
            (cloud @ tangent > 1.65)
            & (cloud @ tangent < 4.1)
            & (cloud @ forward > -2.25)
            & (cloud @ forward < 0.55)
        ]
        if len(local) > 150:
            sides.append((len(local), tangent, center + np.median(local, axis=0)))
    if not sides:
        return None
    return max(sides, key=lambda k: k[0])


def choose(step, center, forward, tangent):
    a = step.w.at[:2]
    current = (a - center) @ tangent
    options = []
    for advance in np.arange(0.32, 1.245, 0.12):
        for height in np.arange(1.16, 2.31, 0.10):
            target = center + (current + advance) * tangent + height * forward
            if (target - center) @ tangent > 2.94:
                continue
            c = step.clear(a, target)
            if not c or norm(target - a) > 1.32:
                continue
            quality = advance + 0.72 * min(0.9, c) - 0.31 * abs(height - 1.88)
            options.append((quality, target))
    if options:
        return max(options, key=lambda k: k[0])[1]


class Inspect(Extended):
    def finish(self, label):
        if label != "lounge survey":
            return super().finish(label)
        from .deeper import extend

        extend(self, "lounge")
        self.survey_corner()
        super(Extended, self).finish(label)

    def survey_corner(self):
        step = _Survey(self, "lounge", 106)
        if not step.refresh():
            return
        center = np.asarray(self.legs[-1]["goal"]["desk"][:2])
        forward = step.normal
        if (self.walker.at[:2] - center) @ forward < 0.61:
            return
        task = aim(step.grid, center, forward)
        if task is None:
            return
        pixels, tangent, target = task
        print("OCCLUDED", pixels, target, tangent, flush=True)
        # A wrist near the edge of the camera frustum can obscure the floor.
        # Obtain another measured sweep from a shifted head before replanning.
        self.walker.tuck()
        self.adjust(0.0, -0.07, "frontier")
        for _ in range(6):
            a = self.walker.at[:2]
            if (a - center) @ tangent > 2.08:
                break
            yaw = bearing(tangent)
            if not step.turn(yaw):
                self.adjust(0.0, -0.09, "frontier")
                if not step.turn(yaw):
                    break
            option = choose(step, center, forward, tangent)
            if option is None:
                break
            if not step.move(option):
                break
        self.adjust(0.0, -0.07, "frontier")
        step.scan(bearing(target - self.walker.at[:2]))
        if step.turn(bearing(target - self.walker.at[:2])):
            self.adjust(0.0, 0.22, "frontier")
            self.panorama()
        print("OCCLUSION FINISH", self.walker.at, flush=True)


if __name__ == "__main__":
    guard()
    p = argparse.ArgumentParser()
    p.add_argument("seeds", nargs="+", type=int)
    o = p.parse_args()
    net = Detector()
    with patch.object(survey, "Survey", Inspect):
        for seed in o.seeds:
            survey.build(seed, net, False, f"corner_{seed}")
