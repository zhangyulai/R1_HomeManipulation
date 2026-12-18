"""Check the approach distance of both hands before choosing an inset."""

from unittest.mock import patch
import argparse
from field import packing
from scripts.safety import guard
from scripts.check_media import read_json, digest
from tasks.tabletop_cli import write
from vision.yolo import Detector
from autonomy.benchmark import digest as canonical
from . import recovery, mission, benchmark


def revision(version):
    return canonical([recovery.revision(version), digest("v41/margin.py")])


def construct(controller, *args, **kwargs):
    task = recovery.construct(controller, *args, **kwargs)
    original = task.deliver

    def deliver():
        # For a short reach the receiving tabletop is close to both hands.
        # Retain only visually supported patches with >= 31 cm to the stance.
        prior = packing.patches

        def visible(f, d, delivered):
            reach = {"apple": 0.382, "cup": 0.4}.get(task.r.prop, 0.42)
            return [a for a in prior(f, d, delivered) if reach - a[2] >= 0.31 - 1e-6]

        with patch.object(packing, "patches", visible):
            return original()

    task.deliver = deliver
    return task


if __name__ == "__main__":
    guard()
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("seed", type=int)
    s = a.parse_args().seed
    cases = {c["seed"]: c for c in read_json(benchmark.PLAN)["batches"]["triple"]}
    c = cases[s]
    t = construct(mission.Mission, s, c["order"], Detector(), verbose=True)
    row = t.run()
    row.update(
        posthoc=True,
        control_sha256=revision(benchmark.signature()),
        edge_margin=True,
        supplemental_hits=sum(
            obj["source"] == "rgbd+carton-fit"
            for event in row["observations"]
            for obj in event.get("objects", [])
        ),
    )
    write(f"outputs/reports/v41_diagnostic_{s}.json", row)
    print("MARGIN", s, row["success"], row["completed"], row["reason"], flush=True)
