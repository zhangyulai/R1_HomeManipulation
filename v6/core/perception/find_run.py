"""Reset-only target assignment. None of the fixture coordinates go to Search."""

from argparse import ArgumentParser
from unittest.mock import patch
from pathlib import Path
import cv2
import numpy as np
from controllers.locomotion import rot
from field import scene
from field.rig import settings
from scripts.safety import guard, inside
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from v51 import rooms, survey, world
from v52.layouts import plan
from vision.yolo import Detector
from whole_table import world as tabletop
from .find import Search
from .wrist import install


def placement(seed, key):
    start, points, _ = scene.episode(seed, "can")
    env = scene.environment(seed)
    if key == "D":
        table = rooms.PLANS[seed % 10].dining
        xy = np.array(table[:2]) + rot(np.deg2rad(table[2])) @ [1.0, 0.0]
    else:
        offset = {"A": [-0.16, -0.02], "C": [-0.18, 0.19], "B": [-0.16, -0.19]}[key]
        xy = env[key] + rot(settings(seed)["angles"][key]) @ offset
    points["can"] = [*xy, 0.0]
    return start, points, "unknown"


def build(net, key, audit=False):
    c = plan()["cases"][5]
    seed = c["seed"]
    params = placement(seed, key)
    original = tabletop.Carrier

    def spawn(m, q, *args):
        if key == "D":
            # The real dining tabletop is 15 mm higher. This is the initial
            # condition passed to the carrier constructor, prior to integration.
            q[m.joint("can_free").qposadr[0] + 2] += 0.015
        return original(m, q, *args)

    with patch.object(scene, "episode", lambda s, o: params), patch.object(
        tabletop, "Carrier", spawn
    ):
        task = Search(seed, ["can"], net, np.array(c["pose"]), True, audit=audit)
    r = task.r
    # All four tabletops may support the can in this pickup-only challenge.
    # Keep every other contact check, including R1 vs table, unchanged.
    geom = r.m.geom("home_dining").id
    r.tables.append(geom)
    r.tables.index = lambda _: 0
    r.allowed[geom, r.can] = r.allowed[r.can, geom] = True
    return install(task)


def main():
    guard()
    p = ArgumentParser()
    p.add_argument("name")
    p.add_argument("key", choices=list("ACDB"))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    require(args.name.isalnum(), "invalid name")
    out = inside("outputs/reports/v53_find_" + args.name + ".json")
    require(not out.exists(), "existing trial")
    seed = 8510
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    t = build(Detector(), args.key, args.audit)
    r = t.r
    initial = r.canpos.copy()
    row = t.run()
    row.update(
        scenario=args.key,
        initial=initial,
        final=r.canpos.copy(),
        pose_error=world.score_pose(world.REFERENCE, t.reset_pose, t.registration),
    )
    if row["found"]:
        row.update(
            localization_mm=1000
            * float(np.linalg.norm(np.subtract(initial, row["found"]["hit"]["xyz"])))
        )
    write(out, survey.clean(row))
    print(
        "END",
        args.key,
        row["success"],
        row["reason"],
        row["collision"],
        bool(row["found"]),
        row.get("localization_mm"),
        row["duration_s"],
        flush=True,
    )


if __name__ == "__main__":
    main()
