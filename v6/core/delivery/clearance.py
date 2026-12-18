"""A development correction for the optional extra turn under hanging foliage."""

from unittest.mock import patch
import numpy as np
import cv2
from scripts.check_media import require
from scripts.safety import guard
from vision.yolo import Detector
from v51.entry import InteriorStep
from .homes import dev, path
from .survey import run

original = InteriorStep.clear


def shoulder_margin(self, start, stop):
    clearance = original(self, start, stop)
    if not clearance:
        return 0.0
    pts = np.linspace(start, stop, 56)
    i, j = self.grid.ij(pts).T
    if np.min(self.known[j, i]) < 0.34 or clearance < 0.49:
        return 0.0
    if self.grid.clearance(stop) < 0.53:
        return 0.0
    return clearance


if __name__ == "__main__":
    guard()
    cv2.setNumThreads(1)
    require(not path("tour").exists(), "tour already exists")
    with patch.object(InteriorStep, "clear", shoulder_margin):
        run(dev(1), Detector(), "tour", True, verbose=True)
