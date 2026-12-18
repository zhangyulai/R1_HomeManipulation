"""Dedicated miss and dropout challenge. All single-task episodes use full contact dynamics."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import gc, multiprocessing
import cv2
import numpy as np
from scripts.check_media import digest, require, read_json
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from v51.survey import clean
from v52.layouts import plan
from v52.retry import Replan
from v52.benchmark import assess
from vision.yolo import Detector
from .wrist import install


def report(name):
    return inside("outputs/reports/v53_wrist_" + str(name) + ".json")


def protocol():
    files = [
        "v53/wrist.py",
        "v53/wrist_test.py",
        "v52/retry.py",
        "v52/sequence.py",
        "v52/mission.py",
        "whole_table/skills.py",
        "field/mission.py",
        "field/perception.py",
        "controllers/arm_ik.py",
        "outputs/reports/v52_starts.json",
        "outputs/reports/v52_plan.json",
    ]
    return dict(
        cases=plan()["cases"][1::10],
        source={p: digest(p) for p in files},
        description="Ten full V5.2 Replan missions with V5.3 wrist servo. First two wrist approach exposures masked and initial closure held open. Reacquire after retreat, lift and complete transfer. Separate from the integrated V5.3 trials.",
    )


def trial(case):
    dst = report(case["key"])
    signature = digest(report("plan"))
    if dst.exists():
        q = read_json(dst)
        require(
            q["plan_sha256"] == signature and q["case"] == case, "wrong cached trial"
        )
        return q
    cv2.setNumThreads(1)
    cv2.setRNGSeed(case["key"])
    task = install(Replan(case["seed"], case["order"], NET, np.array(case["pose"])))
    task.fault_once = True
    sensor = task.vision.sensor
    dark = []

    def masked(frame, stage):
        f = sensor(frame, stage)
        if stage == "approach" and len(dark) < 2:
            dark.append(len(task.vision.events))
            return replace(
                f, rgb=np.zeros_like(f.rgb), depth=np.full_like(f.depth, 0.025)
            )
        return f

    task.vision.sensor = masked
    row = clean(task.run())
    row.update(
        physical_success=row["success"],
        physical_reason=row["reason"],
        case=case,
        plan_sha256=signature,
        blackouts=dark,
        fault_once=True,
    )
    row["reason"] = assess(row)
    row["success"] = row["reason"] is None
    row = clean(row)
    write(dst, row)
    del task
    gc.collect()
    return row


def main():
    global NET
    guard()
    p = ArgumentParser()
    p.add_argument("--workers", type=int, choices=[1, 2], default=2)
    args = p.parse_args()
    description = protocol()
    if not report("plan").exists():
        write(report("plan"), description)
    require(read_json(report("plan")) == description, "changed protocol")
    print("LOCKED", digest(report("plan")), flush=True)
    cv2.setNumThreads(1)
    NET = Detector()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        futures = [pool.submit(trial, c) for c in description["cases"]]
        for job in as_completed(futures):
            r = job.result()
            print(
                r["case"]["key"],
                r["order"],
                r["success"],
                r["reason"],
                r["servo"]["updates"],
                r["servo"]["retries"],
                r["collision"][:1],
                r["duration_s"],
                flush=True,
            )
    require(read_json(report("plan")) == protocol(), "controller changed")


if __name__ == "__main__":
    main()
