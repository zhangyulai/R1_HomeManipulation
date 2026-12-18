"""Independent V5.2 diagnostic. Replan after a new view invalidates a waypoint."""

import cv2
import numpy as np
from vision.yolo import Detector
from scripts.safety import guard, inside
from scripts.check_media import require, digest, read_json
from field.verify import outcome
from tasks.tabletop_cli import write
from v51.deeper import _Survey
from .explore_detour import Detour, plan
from . import explore_eval as base


class Replan(Detour):
    def survey_corner(self):
        super().survey_corner()
        # Only react to live safety screening, never to a coverage score.
        last = self.inspections[-1]
        if last.get("stop") != "fresh depth or gait window rejected":
            return
        step = _Survey(self, "lounge", 155)
        for _ in range(3):
            if not step.refresh() or self.r.d.time + 15 > step.deadline:
                return
            proposal = plan(step)
            if not proposal:
                self.inspections.append(
                    dict(kind="replan", stop="no new reachable frontier")
                )
                return
            start = step.w.at[:2].copy()
            record = dict(
                kind="replan",
                t=float(self.r.d.time),
                start=start.tolist(),
                committed=0,
                **proposal,
            )
            before = step.grid.static.copy()
            self.inspections.append(record)
            print("REPLAN", record, flush=True)
            for point in record["waypoints"]:
                if not step.move(np.asarray(point)):
                    record["stop"] = "fresh depth or gait window rejected"
                    break
                record["committed"] += 1
            if record["committed"]:
                step.scan(record["heading"])
                if (
                    step.refresh()
                    and self.nav.sweep.waist()
                    and self.r.d.time + 40 < step.deadline
                ):
                    self.adjust(0.0, -0.07, "frontier")
                    self.panorama()
            else:
                self.adjust(0.0, -0.03, "frontier_check")
            record.update(
                end_s=float(self.r.d.time),
                new_cells=int(
                    np.count_nonzero((before == 0) & (step.grid.static != 0))
                ),
            )
            if "stop" not in record:
                return


def rerun(seed):
    from unittest.mock import patch

    guard()
    cv2.setNumThreads(1)
    old = base.paths(f"detour_{seed}")
    previous = read_json(old)
    key = f"replan_{seed}"
    file = base.paths(key)
    require(not file.exists(), "diagnostic already recorded")
    folder = inside(f"outputs/maps/v52_explore_{key}")

    def destination(path):
        require(path == f"outputs/maps/v52_explore_{seed}", "unexpected output")
        return folder

    sources = base.signature()
    for k in ("detour", "replan"):
        p = f"v52/explore_{k}.py"
        sources[p] = digest(p)
    with patch.object(base, "Explore", Replan), patch.object(
        base, "inside", destination
    ):
        row = base.trial(seed, Detector())
    row.update(
        supplemental=True,
        initial_sha256=digest(base.paths(seed)),
        previous_sha256=digest(old),
        source=sources,
        original_coverage=previous["original_coverage"],
    )
    write(file, row)
    outcome(row, True)
    require(
        not row["map_loaded"]
        and row["initial_cells"] == 0
        and row["coverage"]["total"] == previous["coverage"]["total"],
        "different map",
    )


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser()
    p.add_argument("seed", type=int, choices=base.LAYOUTS)
    rerun(p.parse_args().seed)
