"""V3.1 preregistered test. No changes to V3 perception, navigation or skills."""

import argparse, gc, hashlib, json, multiprocessing as mp, traceback, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from vision.yolo import NAMES, Detector
from autonomy import mission
from autonomy.benchmark import signature as v3_signature, digest, summary, _canonical
from . import scene
from .rig import Impairment, settings

START = 1260300
COUNT = 300
NET = None


def protocol():
    controls = v3_signature()
    reference = json.loads(inside("outputs/reports/v3_verify.json").read_text())[
        "signature"
    ]
    if controls != reference:
        raise ValueError("V3 changed")
    return dict(
        control_sha256=controls,
        files={
            f: hashlib.sha256(inside(f).read_bytes()).hexdigest()
            for f in ["field/frozen.py", "field/rig.py", "field/scene.py"]
        },
        goal="strictly above 90 percent over all 300",
        cases=[
            dict(seed=START + i, target=NAMES[i % 5], **settings(START + i))
            for i in range(COUNT)
        ],
    )


def execute(seed, name):
    gc.collect()
    disturbance = Impairment(seed)
    # Inject the test plant and reset only. Each worker is a separate process.
    with patch.object(
        mission, "model", lambda seed, moving: scene.model(seed, moving, version=31)
    ), patch.object(mission, "episode", scene.episode), patch.object(
        mission, "initialize", scene.initialize
    ):
        job = mission.Mission(seed, name, NET)
    job.vision.override = disturbance
    row = job.run()
    row["sensor_frames"] = disturbance.n
    row["settings"] = disturbance.config
    return json.loads(_canonical(row))


def trial(case):
    try:
        return execute(case["seed"], case["target"])
    except Exception as exc:
        return dict(
            seed=case["seed"],
            target=case["target"],
            success=False,
            reason=str(exc),
            benchmark_exception=traceback.format_exc(),
            settings=settings(case["seed"]),
        )


def aggregate(rows):
    out = summary(rows)
    for key, fun in [
        ("level", lambda r: r["settings"]["level"]),
        ("speed", lambda r: "fast" if r["settings"]["speed_scale"] > 1.0 else "slow"),
    ]:
        out["by_" + key] = {}
        for r in rows:
            group = out["by_" + key].setdefault(str(fun(r)), dict(n=0, passed=0))
            group["n"] += 1
            group["passed"] += int(r["success"])
    out["meets_goal"] = out["passed"] > COUNT * 0.9 and len(rows) == COUNT
    return out


def main():
    global NET
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    guard()
    plan = protocol()
    NET = Detector()
    if args.pilot:
        row = execute(900000, "can")
        print(row["success"], row["reason"], row["steps"], row["sensor_frames"])
        return
    path = inside("outputs/reports/v31_plan.json")
    if path.exists() and plan != json.loads(path.read_text()):
        raise RuntimeError("existing preregistration changed")
    if not path.exists():
        write(path, plan)
    sig = digest(plan)
    folder = inside(".tmp/field/frozen_" + sig[:18])
    folder.mkdir(exist_ok=True)
    by_seed = {}
    jobs = []
    for c in plan["cases"]:
        k = c["seed"]
        p = inside(folder / f"{k}.json")
        if args.resume and p.exists():
            record = json.loads(p.read_text())
            r = record["row"]
            if (
                record["sig"] != sig
                or record["digest"] != digest(r)
                or (r["target"], r["seed"]) != (c["target"], k)
            ):
                raise RuntimeError("corrupt cache")
            by_seed[k] = r
        else:
            jobs.append(c)
    print("LOCK", sig, len(by_seed), "resumed", flush=True)
    if jobs:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("fork")
        ) as pool:
            tasks = {pool.submit(trial, c): c for c in jobs}
            for f in as_completed(tasks):
                c = tasks[f]
                k = c["seed"]
                row = f.result()
                if (row["target"], row["seed"]) != (c["target"], k):
                    raise RuntimeError("identity mismatch")
                write(folder / f"{k}.json", dict(row=row, sig=sig, digest=digest(row)))
                by_seed[k] = row
                print(
                    len(by_seed),
                    k,
                    row["target"],
                    "PASS" if row["success"] else "FAIL",
                    row["reason"],
                    flush=True,
                )
    if protocol() != plan:
        raise RuntimeError("test changed")
    rows = [by_seed[c["seed"]] for c in plan["cases"]]
    report = dict(
        signature=sig, trials_sha256=digest(rows), summary=aggregate(rows), trials=rows
    )
    write("outputs/reports/v31_evaluation.json", report)
    print(
        "passed",
        report["summary"]["passed"],
        "of",
        len(rows),
        report["summary"]["by_level"],
    )


if __name__ == "__main__":
    main()
