"""Discrete visual feedback for the tabletop reach and placement verification."""

import numpy as np
from vision.camera import Cameras
from vision.detector import locate, NotFound
from scripts.safety import inside


class Guidance:
    def __init__(self, model):
        self.cameras = Cameras(model)
        self.frames = []
        self.events = []
        self.targets = {}
        self.table = None

    def measure(self, data, stage, view, table, plane=False):
        frame = self.cameras.capture(data, view + "_camera")
        result = locate(frame, table, plane)
        self.events.append(
            dict(stage=stage, camera=view + "_camera", time_s=round(float(data.time), 6), **result)
        )
        self.frames.append(frame)
        return np.array(result["xyz"])

    def agree(self, a, b, maximum=0.008):
        if np.linalg.norm(a - b) > maximum:
            raise NotFound("RGB-D estimates disagree; abort before proceeding")

    def acquire(self, data, worktop):
        head = self.measure(data, "acquire", "head", worktop, True)
        self.table = list(worktop)
        self.table[2] = self.events[-1]["table_z_m"]
        side = self.measure(data, "acquire", "left_wrist", self.table)
        self.agree(head, side)
        self.initial = 0.5 * (head + side)
        self.targets["pregrasp"] = self.initial.tolist()
        return self.initial.copy()

    def refine(self, data):
        near = self.measure(data, "approach", "right_wrist", self.table)
        side = self.measure(data, "approach", "left_wrist", self.table)
        self.agree(near, side)
        target = 0.75 * near + 0.25 * side
        self.agree(target, self.initial, 0.012)
        self.targets["approach"] = target.tolist()
        return target

    def confirm(self, data, target):
        near = self.measure(data, "before_close", "right_wrist", self.table)
        self.agree(near, target, 0.006)
        return near

    def confirm_placement(self, data, worktop):
        head = self.measure(data, "after_release", "head", worktop, True)
        side = self.measure(data, "after_release", "left_wrist", worktop)
        self.agree(head, side)
        result = (head + side) / 2
        self.targets["after_release"] = result.tolist()
        return result

    def report(self):
        return dict(
            method="OpenCV HSV + RGB-D cylinder fit",
            observations=self.events,
            targets_world_m=self.targets,
        )

    def save(self):
        if not self.frames:
            return
        values = {
            k: np.stack([getattr(f, k) for f in self.frames])
            for k in ("rgb", "depth", "K", "origin", "rotation")
        }
        np.savez_compressed(
            inside("outputs/traces/vision.npz"),
            **values,
            camera=[v["camera"] for v in self.events],
            time_s=[v["time_s"] for v in self.events]
        )

    def close(self):
        self.cameras.close()
