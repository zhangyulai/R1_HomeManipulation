"""Combined live scenario and raw exposure archive. No changes to an ongoing object state."""

from argparse import ArgumentParser
import gc, re
from unittest.mock import patch
import numpy as np
import cv2
from scripts.safety import guard, inside
from scripts.check_media import digest, require, read_json
from tasks.tabletop_cli import write
from v41 import sensors
from v51 import survey, revisit
from v52 import layouts, capture
from vision.yolo import Detector
from . import mission, obstacle
from .draw import report, draw


def combined():
    return dict(
        layouts.plan()["cases"][0],
        kind="visitor",
        shift=0.235,
        miss=True,
        loss=True,
        move_can=True,
        hide=0,
        chair=dict(start=[-1.26, -0.64], travel=1.32),
    )


def sensor(path):
    return inside(str(path).replace("/v41_", "/v53_"))


def save(t, r, name):
    old = inside

    def path(s):
        return old(str(s).replace("/v52_", "/v53_"))

    with patch.object(capture, "inside", path):
        capture.save(t, r, name)


def create(c, verbose, audit):
    cv2.setRNGSeed(c["key"])
    with obstacle.fixture(c):
        t = mission.build(c, Detector(), verbose, audit, audit)
    obstacle.install(t, c)
    from .feedback import install

    install(t)
    return t


def run(c, name, preview=False, fast=False):
    cv2.setNumThreads(1)
    t = create(c, True, not (preview or fast))
    if preview:
        from whole_table.cli import live

        return live(t, preview == "smoke")
    if fast:
        row = revisit.assess(t.run())
    else:
        audit = t.audit
        previous = audit.previous
        folder = inside(".tmp/v53")
        folder.mkdir(exist_ok=True, parents=True)
        temp = folder / (name + ".ctrl")
        with temp.open("wb") as f:

            def record(m, d):
                previous(m, d)
                f.write(d.ctrl.tobytes())

            audit.previous = record
            with patch.object(sensors, "inside", sensor):
                row = revisit.assess(sensors.capture(t, name))
        require(row["physics"]["controls_sha256"] == digest(temp), "motor archive")
        if row["success"]:
            save(t, row, name)
            commands = np.memmap(temp, np.float64, "r", shape=(t.r.steps, t.m.nu))
            path = inside("outputs/traces/v53_" + name + "_controls.npy")
            np.save(path, commands, allow_pickle=False)
            del commands
            row["motor_sha256"] = digest(path)
        temp.unlink()
    write(report(name), survey.clean(row))
    print(
        "END",
        row["success"],
        row["reason"],
        row["collision"],
        row["duration_s"],
        row.get("physics", {}).get("success"),
        flush=True,
    )
    require(
        row["success"] and row["localized"] and (fast or row["physics"]["success"]),
        "incomplete trial",
    )


if __name__ == "__main__":
    guard()
    p = ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--chair", type=float, nargs=2)
    p.add_argument("--case", type=int)
    g = p.add_mutually_exclusive_group()
    for s in ("fast", "live", "smoke"):
        g.add_argument("--" + s, action="store_true")
    a = p.parse_args()
    if not re.fullmatch("[a-z][a-z0-9_]{0,25}", a.name):
        p.error("bad name")
    if a.case is not None and not 530000 <= a.case <= 530099:
        p.error("unknown case")
    c = combined() if a.case is None else draw()["cases"][a.case - 530000]
    if a.chair and "chair" in c:
        c["chair"].update(start=[-1.26, a.chair[1]], travel=a.chair[0] + 1.26)
    require(a.live or a.smoke or not report(a.name).exists(), "choose a fresh name")
    run(c, a.name, "live" if a.live else "smoke" if a.smoke else False, a.fast)
