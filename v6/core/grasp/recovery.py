"""Diagnostic reruns of fresh failures, always excluded from the locked results."""

import argparse
import gc
from unittest.mock import patch

import numpy as np
from scripts.safety import inside, guard
from scripts.check_media import read_json, digest, require
from tasks.tabletop_cli import write
from vision.yolo import Detector
from autonomy.benchmark import digest as canonical
from field.evaluation import _TRIM
from . import mission, benchmark, contrast


class Wider(mission.Routes):
    """Allow space for sway and pads during an unloaded diagonal approach."""

    def window(self, path, yaw, cross=False):
        approach = (
            not cross
            and self.r.phase == "NAV_SOURCE"
            and not self.r.carrying
            and np.linalg.norm(path[-1] - self.w.at[:2]) > 1.05
        )
        if approach:
            # Expand occupied cells while choosing long windows. Docking has
            # its own short-range approach plan and contact monitoring.
            wide = np.maximum(0, self.grid.distance - 0.135)
            with patch.object(self.grid, "distance", wide):
                item = super().window(path, yaw, cross)
            if item is not None:
                return item
            return None
        return super().window(path, yaw, cross)


def construct(controller, *args, **kwargs):
    with patch.multiple(mission, Routes=Wider, Eyes=contrast.Eyes):
        return controller(*args, **kwargs)


def revision(base):
    return canonical([base, digest("v41/recovery.py"), digest("v41/contrast.py")])


def main():
    guard()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds", type=int, nargs="+")
    o = p.parse_args()
    cases = {c["seed"]: c for c in read_json(benchmark.PLAN)["batches"]["triple"]}
    require(set(o.seeds) <= cases.keys(), "not a sequence seed")
    net = Detector()
    for s in o.seeds:
        c = cases[s]
        t = construct(mission.Mission, s, c["order"], net, verbose=True)
        r = t.run()
        r.update(
            control_sha256=revision(benchmark.signature()),
            posthoc=True,
            supplemental_hits=sum(
                obj["source"] == "rgbd+carton-fit"
                for event in r["observations"]
                for obj in event.get("objects", [])
            ),
        )
        write(f"outputs/reports/v41_diagnostic_{s}.json", r)
        print(
            "RECOVERY",
            s,
            r["completed"],
            r["success"],
            r["reason"],
            r["supplemental_hits"],
            flush=True,
        )
        del t
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)


if __name__ == "__main__":
    main()
