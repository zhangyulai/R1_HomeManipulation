"""Run and record physical delivery missions, including real controller exposures."""

from unittest.mock import patch
import argparse, gc, re
import cv2
import numpy as np
from field.evaluation import _TRIM
from scripts.safety import guard, inside
from scripts.check_media import read_json, digest, require
from tasks.tabletop_cli import write
from vision.yolo import Detector
from whole_table.cli import live
from v41 import sensors
from v41.hand import select
from v51 import survey, catalog, revisit
from v5 import cli as old
from .sequence import Sequence
from .layouts import plan, report
from .pilot import prep


def sensor(path):
    return inside(str(path).replace("/v41_", "/v52_"))


def save(task, row, label):
    with patch.object(
        old, "inside", lambda path: inside(str(path).replace("/v5_", "/v52_"))
    ):
        old.save_trace(task, row, label)
    path = inside(f"outputs/traces/v52_{label}.npz")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    xyz, clock = survey.filtered(data["cloud_xyzrgb"], data["cloud_t"])
    row.update(raw_points=len(data["cloud_t"]), points_3d=len(clock), voxel_m=0.032)
    data.update(cloud_xyzrgb=xyz, cloud_t=clock, prior_grid=task.prior_grid)
    np.savez_compressed(path, **data)
    row["trace_sha256"] = digest(path)
    folder = inside("outputs/maps/v52_" + label)
    task.nav.memory.save(folder, task.nav.grid, task.odom)
    row["map_sha256"] = {
        p: digest(folder / p) for p in ("map.npz", "slam.npz", "places.json")
    }
    catalog.publish(label, folder, row)


def run(label, seed, pose, order, arm="auto", loss=0, preview=False, smoke=False):
    net = Detector()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    task = Sequence(
        seed, order, net, np.array(pose), True, audit=not preview, archive=not preview
    )
    task.hide_first = loss
    select(task, arm)
    if preview:
        return live(task, smoke)
    with patch.object(sensors, "inside", sensor):
        row = revisit.assess(sensors.capture(task, label))
    row.update(requested_arm=arm)
    if row["success"]:
        save(task, row, label)
    write(report(label), survey.clean(row))
    print(
        "RESULT",
        seed,
        label,
        row["success"],
        row["reason"],
        row["duration_s"],
        row["completed"],
        row["collision"][:1],
        row["pose_error"],
        flush=True,
    )
    require(
        row["success"] and row["localized"] and row["physics"]["success"],
        "mission failed",
    )
    del task
    gc.collect()
    if _TRIM is not None:
        _TRIM(0)


def main():
    guard()
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="sample")
    p.add_argument("--demo", choices=["five", "cross"])
    p.add_argument("--case", type=int)
    p.add_argument("--arm", choices=["left", "right", "auto"], default="auto")
    p.add_argument("--lost", type=int, choices=range(10))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--order")
    group.add_argument("--request")
    g = p.add_mutually_exclusive_group()
    for key in ("live", "smoke", "record"):
        g.add_argument("--" + key, action="store_true")
    o = p.parse_args()
    if not re.fullmatch("[a-z][a-z0-9_]{0,25}", o.name):
        p.error("invalid name")
    if o.demo:
        if (
            o.request
            or o.order
            or o.arm != "auto"
            or o.lost is not None
            or o.case is not None
            or o.name != "sample"
        ):
            p.error("Use --demo by itself or with playback flags")
        seed = 8510
        pose = prep(seed, 0)
        label = o.demo
        loss = 3
        order = (
            ["can", "bottle", "apple", "cup", "box"] if o.demo == "five" else ["can"]
        )
    else:
        label = "run_" + o.name
        index = (o.case if o.case is not None else 520000) - 520000
        if not 0 <= index < 100:
            p.error("Choose a case from 520000..520099")
        c = plan()["cases"][index]
        seed, pose = c["seed"], c["pose"]
        loss = o.lost if o.lost is not None else (3 if index % 10 == 0 else 0)
        order = (
            old.request(o.request)
            if o.request
            else (o.order.split(",") if o.order else c["order"])
        )
    run(label, seed, pose, order, o.arm, loss, o.live or o.smoke, o.smoke)
    if o.record:
        from .film import record

        record(label)


if __name__ == "__main__":
    main()
