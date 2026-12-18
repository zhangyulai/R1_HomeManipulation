"""Targeted five-body shelf test. Only the simulator setup knows the arrangement."""

from unittest.mock import patch
import cv2
import numpy as np
import argparse
from xml.etree import ElementTree as ET
from simulation.scene_builder import fmt

from controllers.locomotion import rot
from scripts.safety import guard, inside
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from field import scene
from field.rig import settings
from v51 import rooms
from vision.yolo import Detector
from whole_table import world as tabletop
from v53 import find_run
from v54 import seek_run
from v54.seek import remember
from .clutter import Active, identify
from v41 import objects


def path(label, group="reports", suffix="json", prefix=""):
    return inside(f"outputs/{group}/v6_clutter_{prefix}{label}.{suffix}")


def placement(seed, key):
    start, _, _ = scene.episode(seed, "can")
    if key == "D":
        x, y, a = rooms.PLANS[seed % 10].dining
        angle = np.deg2rad(a) + np.pi
        origin = np.array([x, y])
        half = 1.12
    else:
        angle = settings(seed)["angles"][key] + (np.pi / 2 if key == "B" else 0)
        half = 0.3 if key == "B" else 0.35
        origin = scene.environment(seed)[key]
    side = {"A": 1, "C": -1, "D": 1, "B": 1}[key]
    offset = np.array([-half + 0.205, side * 0.315])
    clutter = {
        "can": [0, 0],
        "bottle": [-0.126, -0.076],
        "cup": [0.105, -0.106],
        "box": [-0.028, 0.138],
        "apple": [0.116, 0.014],
    }
    if key in ("A", "C"):
        clutter["bottle"] = [-0.108, -0.188]
    points = {}
    for name, delta in clutter.items():
        xy = origin + rot(angle) @ (offset + np.array(delta) * [1, side])
        points[name] = [*xy, angle + 0.084 if name == "box" else 0.0]
    return start, points, "unknown"


def build(net, key, previous, audit=True):
    carrier = tabletop.Carrier

    def spawn(m, q, *args):
        # The physical dining table is 15 mm higher. The original reset sets
        # can height. Initialize distractors to the same support before step 1.
        if key == "D":
            for k in ("box", "apple", "cup", "bottle"):
                q[m.joint(k + "_free").qposadr[0] + 2] += 0.015
        return carrier(m, q, *args)

    base = rooms.model

    def model(seed, order, transform):
        def assemble(root):
            # A raised divider built into the counter, occluding the can when
            # seen from the middle of its near side. Collidable as rendered.
            if key in ("A", "C"):
                yaw = settings(seed)["angles"][key]
                side = 1 if key == "A" else -1
                xy = scene.environment(seed)[key] + rot(yaw) @ [-0.282, side * 0.233]
                ET.SubElement(
                    root.find("worldbody"),
                    "geom",
                    name="cubby_end",
                    type="box",
                    material="home_walnut",
                    pos=fmt([*xy, 0.86]),
                    size=".011 .042 .12",
                    euler=fmt([0, 0, yaw]),
                    contype="1",
                    conaffinity="1",
                )
            transform(root)

        return base(seed, order, transform=assemble)

    with patch.object(rooms, "model", model), patch.object(
        find_run, "placement", placement
    ), patch.object(tabletop, "Carrier", spawn), patch.object(
        seek_run, "Delivery", Active
    ):
        t = BASE(net, key, previous, audit)
    r = t.r
    # Only the normal initial contacts between free clutter and its worktop
    # are permitted. Keep object/object and arm/object collisions prohibited.
    support = r.m.geom("table_" + key if key != "D" else "home_dining").id

    def supports():
        for item in r.items:
            if item != r.can:
                r.allowed[support, item] = r.allowed[item, support] = True

    subject = r.subject

    def selected(k):
        subject(k)
        supports()

    r.subject = selected
    supports()
    items = {k: int(r.m.joint(k + "_free").qposadr[0]) for k in r.ids if k != "can"}
    initial = {k: r.d.qpos[a : a + 3].copy() for k, a in items.items()}
    peak = {k: 0.0 for k in items}
    count = 0
    monitor = r.monitor

    def sample():
        nonlocal count
        monitor()
        count += 1
        for k, a in items.items():
            peak[k] = max(
                peak[k], float(np.linalg.norm(r.d.qpos[a : a + 3] - initial[k]))
            )

    r.monitor = sample
    run = t.run

    def archive():
        row = run()
        row.update(distractors=dict(positions=initial, peak_m=peak, poses=count))
        return row

    t.run = archive
    return t


BASE = seek_run.build


def trial(net, key, prev, prefix="", audit=True):
    with patch.object(objects, "identify", identify), patch.multiple(
        seek_run, path=path, build=build
    ):
        return seek_run.trial(net, key, prev, prefix, audit)


if __name__ == "__main__":
    guard()
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("keys")
    args = p.parse_args()
    require(args.tag.isalnum() and set(args.keys) <= set("ACDB"), "pilot keys")
    cv2.setNumThreads(1)
    net = Detector()
    prior = None
    for key in args.keys:
        row = trial(net, key, prior, "dev" + args.tag + "_", False)
        prior = remember(row, prior)
        seek_run.release()
