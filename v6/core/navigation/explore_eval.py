"""Physical, cold-start exploration and delivery in three previously unused layouts."""

import gc
from dataclasses import asdict
import cv2
from scripts.safety import inside, guard
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from field.evaluation import _TRIM
from v51 import survey, world
from vision.yolo import Detector
from .explore import Explore
from .explore_rooms import LAYOUTS, scene


def trial(seed, net):
    with scene(seed):
        sim = Explore(seed, net, True, False)
        row = sim.run()
    grid = sim.nav.grid
    row.update(
        coverage=world.coverage(sim.m, grid),
        atlas_keys=len(sim.atlas),
        layout_spec=asdict(LAYOUTS[seed]),
    )
    folder = inside(f"outputs/maps/v52_explore_{seed}")
    sim.nav.memory.save(folder, grid, sim.odom)
    sim.atlas.save(folder / "atlas.npz")
    row["map_sha256"] = {
        k: digest(folder / k)
        for k in ("map.npz", "atlas.npz", "places.json", "slam.npz")
    }
    print(
        "RESULT",
        seed,
        row["success"],
        row["reason"],
        row["duration_s"],
        row["coverage"],
        row["inspections"],
        flush=True,
    )
    return survey.clean(row)


def signature():
    return {
        p: digest(p)
        for p in [
            "v52/explore.py",
            "v52/explore_rooms.py",
            "v52/explore_eval.py",
            "v51/entry.py",
            "v51/occlusion.py",
            "v51/extended.py",
            "v51/deeper.py",
            "v51/stream.py",
            "v51/cloud.py",
            "v5/navigation.py",
            "field/navigation.py",
            "v5/test_rooms.py",
        ]
        + list(read_json(survey.report("plan"))["source"])
    }


def paths(seed):
    return inside(f"outputs/reports/v52_explore_{seed}.json")


def evaluate():
    guard()
    cv2.setNumThreads(1)
    plan = dict(
        seeds=list(LAYOUTS),
        source=signature(),
        scope="Empty map, one unchanged controller. Three new furniture and partition arrangements in a common shell. Approach and floor geometry used for offline scoring only.",
    )
    dest = paths("plan")
    if not dest.exists():
        write(dest, plan)
    require(read_json(dest) == plan, "survey plan changed")
    net = Detector()
    rows = []
    for seed in LAYOUTS:
        file = paths(seed)
        if not file.exists():
            print("BEGIN", seed, flush=True)
            row = trial(seed, net)
            row["plan_sha256"] = digest(dest)
            write(file, row)
            gc.collect()
            if _TRIM is not None:
                _TRIM(0)
        row = read_json(file)
        require(
            row["seed"] == seed
            and row["plan_sha256"] == digest(dest)
            and row["initial_cells"] == 0
            and not row["map_loaded"],
            "wrong trial",
        )
        for k, v in row["map_sha256"].items():
            require(
                digest(inside(f"outputs/maps/v52_explore_{seed}") / k) == v, "wrong map"
            )
        rows.append(
            {
                k: row[k]
                for k in (
                    "seed",
                    "design",
                    "success",
                    "reason",
                    "steps",
                    "duration_s",
                    "coverage",
                    "collision",
                    "fall",
                    "dropped",
                    "warnings",
                    "atlas_keys",
                    "initial_cells",
                    "first_m2",
                    "mapped_m2",
                    "inspections",
                    "views",
                )
            }
        )
    require(signature() == plan["source"], "controller changed")
    free = sum(r["coverage"]["marked_free"] for r in rows)
    total = sum(r["coverage"]["total"] for r in rows)
    report = dict(
        rows=rows,
        successes=sum(r["success"] for r in rows),
        cells=total,
        marked_free=free,
        free_recall=free / total,
        total_steps=sum(r["steps"] for r in rows),
        plan_sha256=digest(dest),
        report_sha256={str(s): digest(paths(s)) for s in LAYOUTS},
    )
    write(inside("outputs/reports/v52_explore.json"), report)
    print("SUMMARY", report["successes"], free, total, free / total, flush=True)


if __name__ == "__main__":
    evaluate()
