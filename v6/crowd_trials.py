"""Randomized double crossing during loaded R1 deliveries."""

from argparse import ArgumentParser
from dataclasses import asdict
import numpy as np
import cv2
import gc
from scripts.check_media import digest, require, read_json
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from v51.survey import clean
from vision.yolo import Detector
from field.evaluation import _TRIM
from . import crowd_scene as scene


def target(name):
    return inside("outputs/reports/v6_crowd_" + name + ".json")


def trace(name):
    return inside("outputs/traces/v6_crowd_" + name + ".npz")


def one(c, name, net, verbose=False):
    require(
        not target(name).exists() and not trace(name).exists(), "trial already exists"
    )
    cv2.setRNGSeed(c.seed)
    task = scene.build(c, net, verbose)
    r, m = task.r, task.m
    animation = scene.Disturbance(c, m, r.d)
    controls = []
    original = r.observer

    def observe(m, d):
        original(m, d)
        controls.append(d.ctrl.copy())
        animation.start = getattr(task, "crossing_start", None)
        animation.update(d.time + 0.002)

    r.observer = observe
    row = task.run()
    z = r.data()
    np.savez_compressed(
        trace(name),
        time=z["time"],
        qpos=z["qpos"],
        qvel=z["qvel"],
        feet=z["stand_xy"],
        ctrl=np.asarray(controls),
        phase=z["phase"],
        carry=z["carry"],
    )
    data = clean(
        dict(
            row=row,
            case=asdict(c),
            onset=animation.start,
            log=getattr(task, "people_log", {}),
            archive=digest(trace(name)),
        )
    )
    write(target(name), data)
    print(
        "DONE",
        name,
        row["success"],
        row["reason"],
        row["duration_s"],
        row["carry_m"],
        row["collision"],
        round(row["legs"][-1].get("placement_mm", 0), 3),
        flush=True,
    )
    return data


if __name__ == "__main__":
    guard()
    cv2.setNumThreads(1)
    p = ArgumentParser()
    p.add_argument("--pilot", type=int)
    p.add_argument("--tag", default="dev")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    if a.pilot is not None:
        require(a.tag.isalnum(), "invalid tag")
        one(scene.draw(a.pilot, 60471), a.tag + str(a.pilot), Detector(), a.verbose)
