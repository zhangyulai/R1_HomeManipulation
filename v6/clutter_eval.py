"""Four reset-based, targeted clutter tests. Excluded from blind campaign."""

from unittest.mock import patch

import cv2
from scripts.safety import guard
from scripts.check_media import read_json, require, digest
from tasks.tabletop_cli import write
from v54 import seek_eval
from .provenance import validate
from v54.seek_run import release
from vision.yolo import Detector
from .clutter_run import path, trial


def protocol():
    p = validate("clutter_plan")
    base = seek_eval.protocol()
    require(all(p[k] == base[k] for k in ("keys", "seed", "pose")), "start changed")
    require(all(p["sources"].get(k) == v for k, v in base["sources"].items()), "clutter inputs")
    return p


def belief(*args, **kwargs):
    with patch.object(seek_eval, "path", path):
        return seek_eval.belief(*args, **kwargs)


def main():
    guard()
    cv2.setNumThreads(1)
    spec = protocol()
    if not path("plan").exists():
        write(path("plan"), spec)
    require(spec == read_json(path("plan")), "protocol mismatch")
    net = None
    previous = None
    for key in spec["keys"]:
        if not path(key).exists():
            if net is None:
                net = Detector()
            print("BEGIN", key, flush=True)
            trial(net, key, previous)
            release()
        previous = belief(key, previous, read_json(path(key)), save=True)
    require(spec == protocol(), "inputs changed")


if __name__ == "__main__":
    main()
