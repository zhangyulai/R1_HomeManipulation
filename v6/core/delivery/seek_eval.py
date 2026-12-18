"""Four familiar supports, physical deliveries and cross-reset object memory.

Run with python -m v54.seek_eval. Each trial writes its own permanent result.
A failed attempt stays in the denominator and cannot publish a new belief.
"""

import cv2
from scripts.safety import guard
from scripts.check_media import read_json, require, digest
from tasks.tabletop_cli import write
from v53.find_eval import protocol as baseline
from vision.yolo import Detector
from .seek_run import path, trial, release
from .seek import remember


def protocol():
    spec = baseline()
    spec["sources"].update(
        {
            name: digest(name)
            for name in (
                "v54/seek.py",
                "v54/seek_run.py",
                "v54/seek_eval.py",
                "v5/navigation.py",
                "v5/mission.py",
                "v5/recovery.py",
                "v41/objects.py",
                "field/packing.py",
                "field/mission.py",
                "autonomy/audit.py",
                "field/planes.py",
            )
        }
    )
    spec.update(
        description=(
            "Targeted regression on four known support assignments in apartment 8510. "
            "Each mission starts with a new physical reset and the original survey atlas. "
            "Can locations are hidden. Keep only the last verified RGB-D observation after release. "
            "Deliver to the lounge except when found there, then deliver to the nearest kitchen counter. "
            "Includes a moving cart, not the separate pedestrian or furniture tests. "
            "Post-development checks on familiar cases, excluded from blind totals."
        ),
        destinations={"A": "B", "C": "B", "D": "B", "B": "A"},
    )
    return spec


def belief(key, previous, record, save=False):
    require(
        record["scenario"] == key
        and record["plan_sha256"] == digest(path("plan"))
        and record["previous"] == previous,
        "mission or memory changed",
    )
    new = remember(record, previous)
    location = path(key, "maps")
    if not record["success"]:
        require(not location.exists(), "unverified belief written")
        return previous
    require(record["physics"]["success"], "unverified delivery")
    if save and not location.exists():
        write(location, new)
    stored = read_json(location)
    require(stored == new, "recalled position is not the previous RGB-D result")
    return stored


def main():
    guard()
    cv2.setNumThreads(1)
    spec = protocol()
    if not path("plan").exists():
        write(path("plan"), spec)
    require(read_json(path("plan")) == spec, "frozen inputs changed")
    net, previous = None, None
    for key in spec["keys"]:
        if not path(key).exists():
            if net is None:
                net = Detector()
            print("BEGIN", key, flush=True)
            trial(net, key, previous)
            release()
        previous = belief(key, previous, read_json(path(key)), save=True)
    require(spec == protocol(), "controller changed during sequence")


if __name__ == "__main__":
    main()
