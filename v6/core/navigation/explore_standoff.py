"""Inspect gaps at arm's length. Keep a conservative stand-off from blind corners."""

from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np
import cv2
from field.verify import outcome
from scripts.safety import guard, inside
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from vision.yolo import Detector
from . import explore_replan as retry, explore_eval as base
from .explore_detour import plan


def observe_from_aisle(step):
    proposal = plan(step)
    if not proposal:
        return
    target = np.array(proposal["waypoints"][-1])
    # A horizontal depth ray can miss foliage overhanging a small planter.
    # Leave the final metre of travel to the camera rather than the elbows.
    route = []
    for pt in proposal["waypoints"]:
        if np.linalg.norm(target - pt) < 1.0:
            break
        route.append(pt)
    if not route:
        return
    return dict(
        proposal, waypoints=route, frontier_view=target.tolist(), standoff_m=1.0
    )


class Standoff(retry.Replan):
    def survey_corner(self):
        with patch.object(retry, "plan", observe_from_aisle):
            super().survey_corner()


def run(seed):
    guard()
    cv2.setNumThreads(1)
    reference = base.paths(seed)
    last = base.paths(f"replan_{seed}")
    key = f"standoff_{seed}"
    file = base.paths(key)
    require(not file.exists(), "attempt already exists")
    sources = base.signature()
    for k in ("detour", "replan", "standoff"):
        p = f"v52/explore_{k}.py"
        sources[p] = digest(p)

    def destination(path):
        require(path == f"outputs/maps/v52_explore_{seed}", "unexpected output")
        return inside(f"outputs/maps/v52_explore_{key}")

    with patch.object(base, "Explore", Standoff), patch.object(
        base, "inside", destination
    ):
        row = base.trial(seed, Detector())
    row.update(
        supplemental=True,
        source=sources,
        initial_sha256=digest(reference),
        previous_sha256=digest(last),
        original_coverage=read_json(reference)["coverage"],
    )
    write(file, row)
    outcome(row, True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("seed", type=int, choices=base.LAYOUTS)
    run(p.parse_args().seed)
