"""Archive a single uninterrupted order. Every 2 ms command and every 20 ms state."""

from argparse import ArgumentParser
from pathlib import Path
import re
import cv2
import numpy as np

from scripts.safety import guard, inside
from scripts.check_media import require, digest
from tasks.tabletop_cli import write
from v41.audit import ARRAYS
from vision.yolo import Detector
from .wrist import install
from .ten import ReturnMission, ORDER, prep


def paths(name):
    require(
        re.fullmatch(r"[a-z][a-z0-9_]{0,22}", name) and not name.endswith("_verify"),
        "choose a valid ten-trial name",
    )
    stem = "v53_ten_" + name
    return (
        inside("outputs/reports/" + stem + ".json"),
        inside("outputs/traces/" + stem + ".npz"),
    )


def signature():
    return {
        p: digest(p)
        for p in [
            "v53/ten.py",
            "v53/wrist.py",
            "v53/ten_record.py",
            "v52/mission.py",
            "v52/pilot.py",
            "v51/world.py",
            "v5/mission.py",
            "v5/navigation.py",
            "field/packing.py",
            "field/mission.py",
            "field/perception.py",
            "autonomy/audit.py",
            "whole_table/skills.py",
            "simulation/environment.py",
        ]
    }


def record(name):
    guard()
    target, trace = paths(name)
    require(not target.exists() and not trace.exists(), "choose an unused trial name")
    folder = inside(".tmp/v53_ten")
    folder.mkdir(exist_ok=True)
    seed = 8510
    source = signature()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    mission = ReturnMission(seed, ORDER, Detector(), prep(seed, 0), True, audit=True)
    mission.hide_first = 3
    audit = mission.audit
    robot = mission.r
    previous = audit.previous
    temp = inside(folder / (name + ".ctrl"))
    with temp.open("wb") as writer:

        def observer(m, d):
            previous(m, d)
            writer.write(d.ctrl.tobytes())

        audit.previous = observer
        mission.run = mission.run_ten
        install(mission)
        row = mission.run()
    row.update(source=source, friction=robot.friction)
    for leg in row["legs"]:
        leg["target"] = leg["label"]
    print(
        "SOLVED",
        row["success"],
        row["completed"],
        row["reason"],
        row["collision"][:1],
        flush=True,
    )
    require(source == signature(), "control revision changed")
    require(
        row["physics"]["controls_sha256"] == digest(temp), "incomplete motor archive"
    )
    if row["success"]:
        motor = np.memmap(temp, np.float64, "r", shape=(robot.steps, mission.m.nu))
        data = robot.data()
        data["phase"][-1] = robot.phase
        cycle, targets = zip(*([robot.elapsed[0]] + robot.elapsed))
        data.update(
            cycle=cycle,
            target=targets,
            label=[row["order"][i] for i in cycle],
            side=[
                robot.hands.get(i, "") if tm >= row["legs"][i]["aligned_s"] else ""
                for i, tm in zip(cycle, data["time"])
            ],
        )
        with inside(folder / (name + ".npz")).open("wb") as out:
            np.savez_compressed(
                out, **{k: data[k] for k in ARRAYS}, seed=seed, fps=50, commands=motor
            )
        inside(folder / (name + ".npz")).replace(trace)
        row.update(trace_sha256=digest(trace), trace=trace.name)
        del motor
    write(target, row)
    temp.unlink()
    return row


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--name", default="main")
    row = record(p.parse_args().name)
    require(
        row["success"] and row["physics"]["success"],
        "ten-delivery mission did not pass",
    )
