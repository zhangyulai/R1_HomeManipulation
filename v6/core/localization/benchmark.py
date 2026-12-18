"""100 signed cross-session tasks. Never replace failed attempts with another start."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from collections import Counter
import multiprocessing as mp
import gc, traceback
import numpy as np
from autonomy.benchmark import digest as canonical
from field.evaluation import _TRIM
from scripts.safety import guard, inside
from scripts.check_media import read_json, digest, require
from tasks.tabletop_cli import write
from vision.yolo import Detector
from v5 import benchmark as parent
from . import world, rooms
from .survey import file, report, clean
from .revisit import Revisit, assess, reference

NET = None


def protocol():
    maps = {}
    for s in world.SCENES:
        folder, ref = reference(s)
        maps[str(s)] = {**ref["map_sha256"], "report": digest(report(f"map_{s}"))}
    source = {
        p: digest(p)
        for p in [
            "v5/benchmark.py",
            "v5/recovery.py",
            "v5/frontier.py",
            "v5/furniture.py",
        ]
        + [
            "v51/" + k + ".py"
            for k in [
                "matcher",
                "world",
                "rooms",
                "revisit",
                "survey",
                "semantics",
                "core",
                "benchmark",
            ]
        ]
    }
    cases = []
    for i in range(100):
        seed = world.SCENES[i % 10]
        cases.append(
            dict(
                seed=seed,
                design=rooms.layout_name(seed),
                design_id=seed % 10,
                spawn_key=8510000 + i,
                order=[parent.TARGETS[(i // 10 + i % 10) % 5]],
            )
        )
    return dict(
        cases=cases,
        source=source,
        maps=maps,
        parent=parent.signature(),
        min_shift_m=0.64,
        limits=dict(xy_mm=50, yaw_deg=3, localized=95, delivery=90),
        scope="Each apartment is revisited from ten independent kitchen or aisle starts. Each target occurs twice per layout. No failed or unregistered run can be replaced.",
    )


def failure(r):
    if not r["localized"]:
        return "localization outside tolerance: " + str(
            r.get("reason") or "no reliable match"
        )
    if not r["map_loaded"]:
        return "no prior"
    return parent.score(dict(r, map_loaded=False, success=r["physical_success"]))


def case(c, folder, signature, resume):
    key = c["spawn_key"]
    dest = inside(folder / f"{key}.json")
    if resume and dest.exists():
        raw = read_json(dest)
        r = raw["row"]
        require(
            raw["plan"] == signature and raw["digest"] == canonical(r),
            "invalid resume cache",
        )
    else:
        try:
            pose = world.spawn(c["seed"], key)
            task = Revisit(c["seed"], c["order"], NET, pose)
            r = clean(assess(task.run()))
            del task
            r.update(
                spawn_key=key,
                physical_success=r["success"],
                physical_reason=r["reason"],
            )
            r["reason"] = failure(r)
            r["success"] = r["reason"] is None
        except Exception as exc:
            r = {
                **c,
                "reason": str(exc) or "exception",
                "benchmark_exception": traceback.format_exc(),
                "success": False,
                "physical_success": False,
                "localized": False,
                "registration": None,
                "pose_error": None,
                "duration_s": 0,
                "legs": [],
                "completed": 0,
            }
        write(dest, dict(plan=signature, row=r, digest=canonical(r)))
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)
    require(all(c[k] == r[k] for k in c), "case metadata")
    return r


def summarize(rows):
    def group(rs):
        return dict(
            n=len(rs),
            passed=sum(r["success"] for r in rs),
            localized=sum(r["localized"] for r in rs),
        )

    groups = {}
    for key, fn in [
        ("design", lambda r: r["design"]),
        ("object", lambda r: r["order"][0]),
    ]:
        groups[key] = {
            v: group([r for r in rows if fn(r) == v])
            for v in sorted(set(map(fn, rows)))
        }
    hits = [r for r in rows if r["localized"]]
    good = [r for r in rows if r["success"]]

    def stats(xs):
        return (
            dict(
                zip(
                    ("min", "median", "mean", "p95", "max"),
                    map(
                        float,
                        (
                            min(xs),
                            np.median(xs),
                            np.mean(xs),
                            np.percentile(xs, 95),
                            max(xs),
                        ),
                    ),
                )
            )
            if xs
            else {}
        )

    return dict(
        **group(rows),
        rate=len(good) / len(rows),
        groups=groups,
        target_met=len(hits) >= 95 and len(good) >= 90,
        errors_mm=stats([r["pose_error"]["xy_mm"] for r in hits]),
        errors_deg=stats([r["pose_error"]["yaw_deg"] for r in hits]),
        displacement_m=stats([r["pose_error"]["distance_m"] for r in hits]),
        registration_s=stats([r["registration"]["t"] for r in hits]),
        placement_mm=stats([r["legs"][0]["placement_mm"] for r in good]),
        carried_m=stats([r["legs"][0]["stance_path_m"] for r in good]),
        failures=[
            {k: r[k] for k in ("seed", "spawn_key", "reason")}
            for r in rows
            if not r["success"]
        ],
        failures_by_kind={
            k: sum(bool(r.get(k)) for r in rows)
            for k in ("fall", "dropped", "collision", "benchmark_exception", "warnings")
        },
        total_steps=sum(r.get("steps", 0) for r in rows),
        exposures=sum(r.get("views", 0) for r in rows),
        arms=dict(Counter(r["legs"][0]["side"] for r in good)),
    )


def run(workers, resume):
    global NET
    guard()
    p = protocol()
    dst = report("plan")
    if not dst.exists():
        write(dst, p)
    require(p == read_json(dst), "controller, plan or maps changed")
    sig = canonical(p)
    print("Locked", sig, "workers", workers, flush=True)
    folder = inside(".tmp/v51/" + sig[:24])
    folder.mkdir(exist_ok=True, parents=True)
    NET = Detector()
    results = {}
    for attempt in range(3):
        try:
            with ProcessPoolExecutor(
                max_workers=max(1, workers - attempt), mp_context=mp.get_context("fork")
            ) as pool:
                jobs = [
                    pool.submit(case, c, folder, sig, resume or attempt > 0)
                    for c in p["cases"]
                    if c["spawn_key"] not in results
                ]
                for f in as_completed(jobs):
                    row = f.result()
                    results[row["spawn_key"]] = row
                    print(
                        len(results),
                        row["spawn_key"],
                        row["seed"],
                        row["order"][0],
                        row["localized"],
                        row["success"],
                        row["reason"],
                        flush=True,
                    )
            break
        except BrokenProcessPool:
            print("Worker interrupted. Restoring signed trials.", flush=True)
            if attempt == 2:
                raise
    rows = [results[c["spawn_key"]] for c in p["cases"]]
    require(protocol() == p, "control changed")
    data = dict(
        signature=sig,
        trials=rows,
        trials_sha256=canonical(rows),
        summary=summarize(rows),
    )
    write(report("evaluation"), data)
    print(data["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    opt = parser.parse_args()
    run(opt.workers, opt.resume)
