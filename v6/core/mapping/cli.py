"""Run a sensor-driven mission and persist the map, sensor samples and trajectory."""

import argparse
import re
from unittest.mock import patch
import json
import numpy as np
from autonomy.benchmark import _canonical
from field import cli as old
from scripts.safety import guard, inside
from scripts.check_media import read_json, digest
from tasks.tabletop_cli import write
from whole_table.cli import live
from vision.yolo import Detector
from v41 import sensors
from v41.hand import select
from v41.cli import parse as previous
from v41.objects import catalogue
from .benchmark import signature
from .mission import Mission

PRESETS = {
    "demo": (981003, ["can", "bottle", "apple"], "auto"),
    "cola": (981009, ["can"], "right"),
}
RESERVED = {
    "plan",
    "rooms",
    "slam",
    "pilot",
    "verify",
    "evaluation",
    "tests",
    "page",
    "archive",
    "comparison",
    "furniture",
    "replay",
    "recovery",
    "decoded",
    "exploration",
    "live",
    "setup",
    "map",
    "summary",
    "revisit",
    "scan",
    "explore_first",
    "diagnostic",
    "precheck",
}


def request(text):
    if re.search("不要|不能|取消|停止|别|不|没", text):
        raise ValueError("Please use a positive command")
    text = re.sub(r"找到|寻找|找出", "找", text)
    text = re.sub(r"的桌子上|桌子上|餐桌上|茶几上", "桌上", text)
    text = re.sub(r"带到|送往|运到", "送到", text)
    return previous(text)


def safe(name):
    return bool(
        re.fullmatch("[a-z][a-z0-9_]{0,34}", name)
        and not name.endswith(("_video", "_control"))
        and name not in RESERVED
    )


def sensor_file(path):
    return inside(str(path).replace("/v41_", "/v5_"))


def save_trace(task, row, name):
    r = task.r
    data = r.data()
    data["phase"][-1] = r.phase
    cycle, targets = zip(*([r.elapsed[0]] + r.elapsed))
    data.update(
        seed=task.seed,
        fps=50,
        cycle=cycle,
        target=targets,
        label=[task.order[k] for k in cycle],
        side=[
            r.hands.get(k, "") if tm >= row["legs"][k].get("aligned_s", 1e8) else ""
            for k, tm in zip(cycle, data["time"])
        ],
        odom=task.poses,
        **task.nav.grid.export(),
        **task.nav.memory.export(),
    )
    np.savez_compressed(inside(f"outputs/traces/v5_{name}.npz"), **data)


def archive(task, name, arm, version, recall, variant=None):
    extension = digest(f"v5/{variant}.py") if variant else None
    with patch.object(sensors, "inside", sensor_file):
        row = sensors.capture(task, name)
    if version != signature():
        raise RuntimeError("source changed during mission")
    row.update(
        control_sha256=version,
        fault_injected=task.fault_once,
        requested_arm=arm,
        recall=recall,
    )
    if variant:
        if digest(f"v5/{variant}.py") != extension:
            raise RuntimeError("Extension changed during execution")
        row.update(
            variant=variant, extension_sha256=extension, posthoc=variant == "recovery"
        )
    if task.r.elapsed:
        save_trace(task, row, name)
    with patch.object(
        old, "inside", lambda _: inside(f"outputs/images/v5_{name}_control.png")
    ):
        old.sheet(task.vision.gallery, name)
    if row["success"]:
        folder = inside(f"outputs/maps/v5_{name}")
        task.nav.memory.save(folder, task.nav.grid, task.odom)
        row["map_sha256"] = {
            f: digest(folder / f) for f in ["slam.npz", "map.npz", "places.json"]
        }
        row["points_3d"] = sum(map(len, task.nav.memory.cloud))
    write(f"outputs/reports/v5_{name}.json", json.loads(_canonical(row)))
    return row


def restore(task, name):
    if not safe(name):
        raise ValueError("Invalid stored map name")
    past = read_json(f"outputs/reports/v5_{name}.json")
    if task.seed != past["seed"] or not past["success"]:
        raise ValueError("Use the original apartment seed and a successful run.")
    folder = inside("outputs/maps/v5_" + name)
    if any(digest(folder / k) != h for k, h in past["map_sha256"].items()):
        raise ValueError("map files changed")
    task.nav.memory.load(folder, task.nav.grid, task.odom)


def main():
    guard()
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--request")
    group.add_argument("--order")
    p.add_argument("--seed", type=int, default=981003)
    p.add_argument("--name", default="sample")
    p.add_argument("--recall")
    p.add_argument("--arm", default="auto", choices=["auto", "left", "right"])
    for arg in ("audit", "miss", "live", "smoke", "explore", "enhanced"):
        p.add_argument("--" + arg, action="store_true")
    o = p.parse_args()
    try:
        order = (
            request(o.request)
            if o.request is not None
            else [
                s.strip()
                for s in (o.order if o.order is not None else "can").split(",")
            ]
        )
        catalogue(order)
    except ValueError as exc:
        p.error(str(exc))
    if not safe(o.name) or o.name == o.recall:
        p.error("Choose a new output label")
    if o.name in PRESETS and (
        (o.seed, order, o.arm) != PRESETS[o.name]
        or not o.audit
        or o.miss
        or o.recall
        or o.explore
        or o.enhanced
    ):
        p.error("Reserved presentation label. Use --name sample for custom settings")
    version = signature()
    if o.name == "remembered" and (
        (o.seed, order, o.arm) != PRESETS["cola"]
        or not o.audit
        or o.miss
        or o.enhanced
        or o.recall != "cola"
    ):
        p.error("Reserved name for verified cola revisit")
    if o.name == "active" and (
        (o.seed, order, o.arm) != PRESETS["cola"]
        or not o.audit
        or o.miss
        or not o.explore
    ):
        p.error("Reserved name for active survey")
    cls = Mission
    variant = None
    if o.enhanced:
        if o.explore or o.recall:
            p.error("Use --enhanced alone for a fresh map")
        from .recovery import RecoveryMission

        cls = RecoveryMission
        variant = "recovery"
    if o.explore:
        if o.recall:
            p.error("Use --explore on a new map")
        from .frontier import FrontierMission

        cls = FrontierMission
        variant = "frontier"
    t = cls(
        o.seed,
        order,
        Detector(),
        verbose=True,
        audit=o.audit,
        archive=not (o.smoke or o.live),
    )
    select(t, o.arm)
    t.fault_once = o.miss
    if o.recall:
        restore(t, o.recall)
    if o.live or o.smoke:
        return live(t, o.smoke)
    row = archive(t, o.name, o.arm, version, o.recall, variant)
    print(
        o.name,
        row["success"],
        row["completed"],
        row["duration_s"],
        row["reason"],
        flush=True,
    )
    if not row["success"]:
        raise SystemExit(row["reason"])
    if o.audit and not row["physics"]["success"]:
        raise SystemExit(row["physics"]["reason"])


if __name__ == "__main__":
    main()
